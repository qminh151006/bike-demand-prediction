from pathlib import Path
import os
import pickle
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


# Đường dẫn và cấu hình dự án
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_model_xgboost.pkl"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
APP_TIMEZONE = ZoneInfo("Asia/Ho_Chi_Minh")

# Màu sắc biểu đồ
TEAL = "#147D92"
INK = "#18313D"
GOLD = "#E6A923"
CORAL = "#D95D56"

WEEKDAYS = [
    "Thứ hai",
    "Thứ ba",
    "Thứ tư",
    "Thứ năm",
    "Thứ sáu",
    "Thứ bảy",
    "Chủ nhật",
]

WEATHER_LABELS = {
    1: "Trời quang hoặc ít mây",
    2: "Sương mù hoặc nhiều mây",
    3: "Mưa nhỏ hoặc mưa vừa",
    4: "Mưa lớn hoặc dông",
}   
def set_weather_widget_values(weather_data):
    st.session_state["temperature_input"] = float(
        weather_data.get("temperature", 20.0)
    )
    st.session_state["humidity_input"] = int(
        weather_data.get("humidity", 60)
    )
    st.session_state["weather_input"] = int(
        weather_data.get("weather", 1)
    )

@st.cache_resource
def load_model_bundle():
    """Đọc mô hình đã huấn luyện."""
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_data
def load_training_defaults():
    """Lấy giá trị trung vị làm giá trị mặc định cho các đặc trưng lịch sử."""
    train_df = pd.read_csv(TRAIN_PATH)

    return {
        "windspeed": float(train_df["windspeed"].median()),
        "lag_1": float(train_df["lag_1"].median()),
        "lag_2": float(train_df["lag_2"].median()),
        "lag_24": float(train_df["lag_24"].median()),
        "lag_168": float(train_df["lag_168"].median()),
    }


def get_weather_api_key():
    """Đọc API key từ Streamlit secrets hoặc biến môi trường."""
    try:
        return (
            st.secrets.get("OPENWEATHER_API_KEY")
            or os.getenv("OPENWEATHER_API_KEY")
        )
    except FileNotFoundError:
        return os.getenv("OPENWEATHER_API_KEY")


@st.cache_data(ttl=600, show_spinner=False)
def fetch_current_weather(city, api_key):
    """Lấy thời tiết hiện tại từ OpenWeatherMap."""
    response = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={
            "q": city,
            "appid": api_key,
            "units": "metric",
            "lang": "vi",
        },
        timeout=10,
    )
    response.raise_for_status()

    payload = response.json()
    weather_id = int(payload["weather"][0]["id"])

    if weather_id in (800, 801):
        weather_class = 1
    elif 700 <= weather_id < 800 or 802 <= weather_id <= 804:
        weather_class = 2

    elif(
        300 <= weather_id <= 321
        or weather_id in (500, 501, 520, 521)
    ):
        weather_class = 3

    elif(
            200 <= weather_id <= 232
    or weather_id in (502, 503, 504, 511, 522, 531)
    ):
            weather_class = 4
    else:
        weather_class = 2
    
    return {
        "temperature": float(payload["main"]["temp"]),
        "humidity": int(payload["main"]["humidity"]),
        "weather": weather_class,
        "description": payload["weather"][0]["description"].capitalize(),
        "city": payload["name"],
    }


def build_input_row(
    selected_date,
    hour,
    temperature_c,
    humidity_percent,
    weather,
    workingday,
    holiday,
    feature_columns,
):
    """Tạo một dòng đặc trưng đầu vào cho mô hình."""
    timestamp = pd.Timestamp(selected_date) + pd.Timedelta(hours=hour)

    hour = timestamp.hour
    month = timestamp.month
    year = timestamp.year
    day_of_week = timestamp.dayofweek

    season = {
        1: 1, 2: 1, 3: 1,
        4: 2, 5: 2, 6: 2,
        7: 3, 8: 3, 9: 3,
        10: 4, 11: 4, 12: 4,
    }[month]

    normalized_temperature = temperature_c / 41.0
    normalized_humidity = humidity_percent / 100.0
    defaults = load_training_defaults()

    values = {
        "yr": int(year >= 2012),
        "mnth": month,
        "hr": hour,
        "holiday": holiday,
        "weekday": day_of_week,
        "workingday": workingday,
        "season": season,
        "temp": normalized_temperature,
        "atemp": normalized_temperature,
        "hum": normalized_humidity,
        "windspeed": defaults["windspeed"],
        "hour": hour,
        "day": timestamp.day,
        "month": month,
        "year": year,
        "day_of_week": day_of_week,
        "day_of_year": timestamp.dayofyear,
        "is_weekend": int(day_of_week >= 5),
        "is_workingday": workingday,
        "rush_hour": int(hour in [7, 8, 9, 16, 17, 18, 19]),
        "weathersit": weather,
        "lag_1": defaults["lag_1"],
        "lag_2": defaults["lag_2"],
        "lag_24": defaults["lag_24"],
        "lag_168": defaults["lag_168"],
    }

    return pd.DataFrame(
        [[values[column] for column in feature_columns]],
        columns=feature_columns,
    )


def build_next_24h_predictions(
    start_time,
    temperature_c,
    humidity_percent,
    weather,
    workingday,
    holiday,
    model,
    feature_columns,
):
    """Dự đoán nhu cầu cho 24 giờ bắt đầu từ thời điểm đã chọn."""
    timestamps = [
        pd.Timestamp(start_time) + pd.Timedelta(hours=offset)
        for offset in range(24)
    ]

    hourly_rows = pd.concat(
        [
            build_input_row(
                timestamp.date(),
                timestamp.hour,
                temperature_c,
                humidity_percent,
                weather,
                workingday,
                holiday,
                feature_columns,
            )
            for timestamp in timestamps
        ],
        ignore_index=True,
    )

    predictions = model.predict(hourly_rows)

    return pd.DataFrame({
        "Thời gian": timestamps,
        "Giờ": [timestamp.strftime("%H:%M") for timestamp in timestamps],
        "Số lượng dự báo": [
            max(0.0, float(value))
            for value in predictions
        ],
    })


def fmt(value):
    """Định dạng số theo kiểu Việt Nam, ví dụ 1.234."""
    return f"{value:,.0f}".replace(",", ".")


def build_chart(hourly):
    times = pd.to_datetime(hourly["Thời gian"]).dt.tz_localize(None)
    values = hourly["Số lượng dự báo"]
    peak_index = int(values.idxmax())

    # Chừa khoảng trống phía trên điểm cao nhất để nhãn không bị sát mép.
    y_max = max(float(values.max()) * 1.15, 10)

    chart = go.Figure()

    chart.add_trace(go.Scatter(
        x=times,
        y=values,
        mode="lines+markers",
        name="Nhu cầu dự báo",
        line=dict(color=TEAL, width=3, shape="linear"),
        marker=dict(color=TEAL, size=5),
        fill="tozeroy",
        fillcolor="rgba(20,125,146,0.12)",
        hovertemplate=(
            "%{x|%d/%m/%Y %H:%M}"
            "<br><b>%{y:,.0f}</b> lượt thuê"
            "<extra></extra>"
        ),
    ))

    chart.add_trace(go.Scatter(
        x=[times.iloc[0]],
        y=[values.iloc[0]],
        mode="markers",
        name="Giờ bắt đầu",
        marker=dict(
            color=GOLD,
            size=13,
            line=dict(color="#FFFFFF", width=2),
        ),
        hoverinfo="skip",
    ))

    chart.add_trace(go.Scatter(
        x=[times.iloc[peak_index]],
        y=[values.iloc[peak_index]],
        mode="markers+text",
        name="Giờ cao điểm",
        marker=dict(
            color=CORAL,
            size=13,
            line=dict(color="#FFFFFF", width=2),
        ),
        text=[f"{fmt(values.iloc[peak_index])} lượt"],
        textposition="top center",
        textfont=dict(color=CORAL, size=13),
        hoverinfo="skip",
    ))

    chart.update_layout(
        height=460,
        margin=dict(l=20, r=30, t=55, b=20),
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", color=INK, size=13),
        legend=dict(
            orientation="h",
            y=1.12,
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            title="Thời gian",
            tickformat="%H:%M",
            tick0=times.iloc[0],
            dtick=3 * 60 * 60 * 1000,
            showgrid=False,
            linecolor="#C7D8D5",
        ),
        yaxis=dict(
            title="Lượt thuê",
            range=[0, y_max],
            rangemode="tozero",
            gridcolor="rgba(140,160,170,0.25)",
            zeroline=True,
            zerolinecolor="#9BAEB7",
        ),
    )

    return chart


# Cấu hình trang
st.set_page_config(
    page_title="Dự báo nhu cầu thuê xe",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Kiểm tra dữ liệu và mô hình trước khi mở giao diện
if not MODEL_PATH.exists() or not TRAIN_PATH.exists():
    st.error(
        "Chưa có mô hình hoặc dữ liệu huấn luyện. "
        "Hãy chạy notebook 12_Model_Saving trước.",
        icon=":material/error:",
    )
    st.stop()


bundle = load_model_bundle()
model = bundle["model"]
feature_columns = bundle["feature_columns"]

current_time = datetime.now(APP_TIMEZONE).replace(
    minute=0,
    second=0,
    microsecond=0,
)


# Thanh bên: cài đặt kịch bản dự báo
with st.sidebar:
    st.title("🚲 Bike demand")
    st.caption("Bảng điều khiển dự báo nhu cầu thuê xe")

    st.badge(
        "XGBoost · sẵn sàng",
        icon=":material/check_circle:",
        color="green",
    )

    st.subheader("Thời điểm")
    selected_date = st.date_input(
        "Ngày bắt đầu",
        value=current_time.date(),
    )

    hour = st.selectbox(
        "Giờ bắt đầu",
        options=list(range(24)),
        index=current_time.hour,
        format_func=lambda value: f"{value:02d}:00",
    )

    st.subheader("Thời tiết")
    city = st.text_input("Thành phố", value="Hanoi")
    api_key = get_weather_api_key()
    weather_data = st.session_state.get("weather_data", {})
    city_query = city.strip()

    if (
        api_key
        and city_query
        and (
            not weather_data
            or weather_data.get("query") != city_query
        )
    ):
        try:
            weather_data = fetch_current_weather(city_query, api_key)
            weather_data["query"] = city_query
            st.session_state["weather_data"] = weather_data
            set_weather_widget_values(weather_data)
        except requests.RequestException:
            st.warning(
                "Không lấy được thời tiết tự động. "
                "Bạn có thể nhập thông số thủ công."
            )

    if st.button(
        "Cập nhật thời tiết",
        icon=":material/refresh:",
        width="stretch",
    ):
        if not api_key:
            st.error(
                "Chưa cấu hình OPENWEATHER_API_KEY. "
                "Bạn vẫn có thể nhập thời tiết thủ công."
            )
        else:
            try:
                fetch_current_weather.clear()
                weather_data = fetch_current_weather(city_query, api_key)
                weather_data["query"] = city_query
                st.session_state["weather_data"] = weather_data
                set_weather_widget_values(weather_data)
                st.rerun()
            except requests.RequestException:
                st.error("Không lấy được thời tiết. Hãy kiểm tra tên thành phố và API key.")

    weather_data = st.session_state.get("weather_data", weather_data)

    if weather_data:
        st.success(
            f"{weather_data['city']} · "
            f"{weather_data['description']}"
        )
    elif not api_key:
        st.caption(
            "Chưa có API thời tiết; nhập thông số bên dưới."
        )

    st.session_state.setdefault(
        "temperature_input",
        float(weather_data.get("temperature", 20.0)),
        )
    st.session_state.setdefault(
        "humidity_input",
        int(weather_data.get("humidity", 60)),
    )
    st.session_state.setdefault(
        "weather_input",
        int(weather_data.get("weather", 1)),
    )

    temperature_c = st.number_input(
        "Nhiệt độ (°C)",
        min_value=-20.0,
        max_value=45.0,
        step=0.5,
        key="temperature_input",
    )

    humidity_percent = st.slider(
        "Độ ẩm (%)",
        min_value=0,
        max_value=100,
        key="humidity_input",
    )

    weather = st.selectbox(
        "Điều kiện thời tiết",
        options=[1, 2, 3, 4],
        key="weather_input",
        format_func=lambda value: WEATHER_LABELS[value],
    )

    st.subheader("Lịch trong ngày")

    day_type = st.radio(
        "Chọn loại ngày",
        options=["Ngày làm việc", "Ngày lễ"],
        index=0,
        horizontal=True,
        key="day_type",
    )

    workingday = int(day_type == "Ngày làm việc")
    holiday = int(day_type == "Ngày lễ")

    predict_clicked = st.button(
        "Dự báo 24 giờ",
        type="primary",
        icon=":material/analytics:",
        width="stretch",
    )


# Lưu kịch bản mới khi người dùng bấm nút dự báo
if predict_clicked or "forecast_inputs" not in st.session_state:
    st.session_state["forecast_inputs"] = {
        "date": selected_date,
        "hour": hour,
        "temperature": temperature_c,
        "humidity": humidity_percent,
        "weather": weather,
        "workingday": workingday,
        "holiday": holiday,
        "city": city_query or "Hanoi",
    }


# Tính dự báo từ kịch bản đã lưu
fi = st.session_state["forecast_inputs"]

forecast_start = datetime.combine(
    fi["date"],
    dtime(fi["hour"]),
    tzinfo=APP_TIMEZONE,
)

hourly_data = build_next_24h_predictions(
    forecast_start,
    fi["temperature"],
    fi["humidity"],
    fi["weather"],
    fi["workingday"],
    fi["holiday"],
    model,
    feature_columns,
)

values = hourly_data["Số lượng dự báo"]
peak_row = hourly_data.loc[values.idxmax()]
low_row = hourly_data.loc[values.idxmin()]
weekday_name = WEEKDAYS[forecast_start.weekday()]
average_value = values.mean()


# Tiêu đề và thông tin kịch bản
st.title("Nhu cầu thuê xe đạp")

st.write(
    f"Dự báo 24 giờ từ "
    f"**{forecast_start:%H:%M} · {weekday_name}, "
    f"{forecast_start:%d/%m/%Y}** tại **{fi['city']}**."
)

st.caption(
    f"Kịch bản thời tiết: {fi['temperature']:.1f} °C · "
    f"độ ẩm {fi['humidity']}% · "
    f"{WEATHER_LABELS[fi['weather']]}"
)

if not predict_clicked:
    st.caption(
        "Để cập nhật kết quả, chỉnh thông số bên trái "
        "rồi bấm **Dự báo 24 giờ**."
    )


# Các chỉ số chính
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

kpi1.metric(
    "Giờ cao điểm",
    f"{peak_row['Thời gian']:%H:%M}",
    f"{fmt(peak_row['Số lượng dự báo'])} lượt",
)

kpi2.metric(
    "Tổng dự báo 24 giờ",
    f"{fmt(values.sum())} lượt",
)

kpi3.metric(
    "Trung bình mỗi giờ",
    f"{fmt(average_value)} lượt",
)

kpi4.metric(
    "Giờ vắng nhất",
    f"{low_row['Thời gian']:%H:%M}",
    f"{fmt(low_row['Số lượng dự báo'])} lượt",
)


# Các trang nội dung
overview_tab, detail_tab = st.tabs([
    "Tổng quan",
    "Chi tiết theo giờ",
])


with overview_tab:
    st.subheader("Diễn biến nhu cầu trong 24 giờ")
    st.caption(
        "Di chuột lên biểu đồ để xem dự báo tại từng thời điểm."
    )

    st.plotly_chart(
        build_chart(hourly_data),
    width="stretch",
    config={
        "displayModeBar": True,
        "scrollZoom": True,},
    )

    st.info(
        f"Nên chuẩn bị nhiều xe nhất vào khoảng "
        f"**{peak_row['Thời gian']:%H:%M}** "
        f"(ước tính {fmt(peak_row['Số lượng dự báo'])} lượt)."
    )


with detail_tab:
    st.subheader("Bảng dự báo từng giờ")

    table = hourly_data[
        ["Thời gian", "Số lượng dự báo"]
    ].copy()

    table["Thời gian"] = pd.to_datetime(
        table["Thời gian"]
    ).dt.strftime("%H:%M · %d/%m/%Y")

    table["Số lượng dự báo"] = (
        table["Số lượng dự báo"]
        .round(0)
        .astype(int)
    )

    table.columns = [
        "Thời gian",
        "Nhu cầu dự báo (lượt)",
    ]

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
    )

    csv_data = table.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        "Tải bảng dự báo (CSV)",
        data=csv_data,
        file_name=(
            f"bike_demand_{forecast_start:%Y%m%d_%H%M}.csv"
        ),
        mime="text/csv",
        icon=":material/download:",
    )

st.caption(
    "Bike Demand Prediction · XGBoost · "
    "Dự báo nhu cầu thuê xe theo giờ"
)