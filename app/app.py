import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import sys
import plotly.graph_objects as go

sys.path.append("../utils")
from forecast import forecast_next_days

st.set_page_config(page_title="Weather AI", layout="wide")

# =========================
# LOAD MODEL & DATA
# =========================
model = load_model("../saved/weather_model.h5", compile=False)
scaler = joblib.load("../saved/scaler.pkl")

df = pd.read_csv("../data/weather_forecast_data.csv")
df.columns = df.columns.str.strip().str.lower()

df['rain'] = df['rain'].map({'rain': 1, 'no rain': 0})

if 'rainfall' not in df.columns:
    df['rainfall'] = df['rain'] * np.random.uniform(0, 10, size=len(df))

# =========================
# UI STYLE
# =========================
st.markdown("""
<style>
.card {
    background: linear-gradient(135deg, #6dd5ed, #2193b0);
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    color: white;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================
st.markdown("## 🌤 Smart Weather AI Dashboard")

# =========================
# PREVIOUS WEATHER CARDS
# =========================
last = df.iloc[-1]

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="card">
        🌡 {last['temperature']:.1f} °C<br>
        Temperature
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="card">
        💧 {last['humidity']:.1f}%<br>
        Humidity
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="card">
        🌬 {last['wind_speed']:.1f}<br>
        Wind Speed
    </div>
    """, unsafe_allow_html=True)

st.divider()

# =========================
# FORECAST SECTION
# =========================
st.subheader("📅 Forecast")

days = st.slider("Select Forecast Days", 1, 7, 7)

if st.button("🔮 Predict Weather"):

    data = df[['temperature', 'humidity', 'pressure', 'wind_speed', 'rain', 'rainfall']]
    scaled = scaler.transform(data)

    last_seq = scaled[-10:]

    temp, rain, rainfall = forecast_next_days(model, last_seq, days)

    temp_real = []
    rainfall_real = []

    for i in range(len(temp)):
        dummy = [0]*6

        dummy[0] = temp[i]
        temp_real.append(scaler.inverse_transform([dummy])[0][0])

        dummy[5] = rainfall[i]
        rainfall_real.append(scaler.inverse_transform([dummy])[0][5])

    # =========================
    # SUMMARY CARDS
    # =========================
    st.subheader("📊 Summary")

    c1, c2, c3 = st.columns(3)

    c1.metric("🌡 Avg Temp", f"{np.mean(temp_real):.2f} °C")
    c2.metric("🌧 Avg Rainfall", f"{np.mean(rainfall_real):.2f} mm")
    c3.metric("☁ Rain Days", f"{sum(rain)} / {days}")

    # =========================
    # TEMPERATURE GRAPH
    # =========================
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(y=temp_real, mode='lines+markers'))
    fig1.update_layout(title="🌡 Temperature Forecast")
    st.plotly_chart(fig1, use_container_width=True)

    # =========================
    # RAINFALL GRAPH
    # =========================
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(y=rainfall_real))
    fig2.update_layout(title="🌧 Rainfall (mm)")
    st.plotly_chart(fig2, use_container_width=True)

    # =========================
    # RAIN PREDICTION
    # =========================
    st.subheader("🌧 Rain Prediction")

    cols = st.columns(days)

    for i in range(days):
        with cols[i]:
            if rain[i] == 1 or rainfall_real[i] > 1:
                st.success(f"Day {i+1}\n🌧 Rain")
            else:
                st.warning(f"Day {i+1}\n☀ No Rain")

    # =========================
    # TABLE
    # =========================
    st.subheader("📋 Detailed Forecast")

    result_df = pd.DataFrame({
        "Day": [f"Day {i+1}" for i in range(days)],
        "Temperature (°C)": np.round(temp_real, 2),
        "Rainfall (mm)": np.round(rainfall_real, 2),
        "Rain": ["Yes" if r==1 else "No" for r in rain]
    })

    st.dataframe(result_df, use_container_width=True)