import streamlit as st
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide")
st.title("🌱 Smart Irrigation Recommendation System")

# Load Models
model_need = joblib.load("models/irrigation_needed.pkl")
model_type = joblib.load("models/irrigation_type.pkl")
model_water = joblib.load("models/water_amount.pkl")
model_duration = joblib.load("models/duration.pkl")

# =========================
# SIDEBAR INPUTS
# =========================

st.sidebar.header("🌾 Field Conditions")

soil = st.sidebar.slider("Soil Moisture",0.0,100.0,25.0)
temp = st.sidebar.slider("Temperature",0.0,50.0,30.0)
hum = st.sidebar.slider("Humidity",0.0,100.0,50.0)
rain = st.sidebar.slider("Rainfall",0.0,100.0,10.0)
days = st.sidebar.slider("Days Since Last Irrigation",1,15,5)

crop = st.sidebar.selectbox("Crop Type",["Rice","Wheat","Maize","Vegetables"])
soil_type = st.sidebar.selectbox("Soil Type",["Sandy","Clay","Loamy"])

input_data = pd.DataFrame([{
    "soil_moisture":soil,
    "temperature":temp,
    "humidity":hum,
    "rainfall":rain,
    "days_since_last_irrigation":days,
    "crop_type":crop,
    "soil_type":soil_type
}])

tabs = st.tabs(["📊 Recommendation","📈 Visualizations","🔥 Advanced Analytics"])

# =====================================================
# TAB 1 — RECOMMENDATION
# =====================================================

with tabs[0]:

    need = model_need.predict(input_data)[0]
    prob = model_need.predict_proba(input_data)[0][1]

    if need == 1:
        st.error("Irrigation Required 🌊")

        irr_type = model_type.predict(input_data)[0]
        water = model_water.predict(input_data)[0]
        duration = model_duration.predict(input_data)[0]

        col1,col2,col3 = st.columns(3)
        col1.metric("Irrigation Type",irr_type)
        col2.metric("Water Amount (Liters)",round(water,2))
        col3.metric("Duration (Minutes)",round(duration,2))

    else:
        st.success("No Irrigation Required 🌿")

    st.metric("Prediction Confidence", f"{prob*100:.2f}%")

# =====================================================
# TAB 2 — VISUALIZATIONS
# =====================================================

with tabs[1]:

    df = pd.read_csv("irrigation_data.csv")

    df["Decision"] = df["Irrigation_Needed"].map({
        0:"No Irrigation 🌿",
        1:"Irrigation Required 🌊"
    })

    # -------- 2D SCATTER --------
    st.subheader("🌿 2D Scatter Plot")

    x = st.selectbox("X-axis", df.columns[:5])
    y = st.selectbox("Y-axis", df.columns[:5], index=1)

    fig_scatter = px.scatter(
        df,
        x=x,
        y=y,
        color="Decision",
        color_discrete_map={
            "No Irrigation 🌿":"#2E8B57",
            "Irrigation Required 🌊":"#FF8C00"
        },
        title="Irrigation Decision Scatter"
    )

    st.plotly_chart(fig_scatter,use_container_width=True)

    # -------- 2D DENSITY --------
    st.subheader("🌊 2D Density Contour")

    fig_density = px.density_contour(
        df,
        x=x,
        y=y,
        color="Decision",
        color_discrete_map={
            "No Irrigation 🌿":"#2E8B57",
            "Irrigation Required 🌊":"#FF8C00"
        },
        title="Decision Density Regions"
    )

    st.plotly_chart(fig_density,use_container_width=True)

    # -------- 3D --------
    st.subheader("🌍 3D Irrigation Visualization")

    z = st.selectbox("Z-axis", df.columns[:5], index=2)

    fig3d = px.scatter_3d(
        df,
        x=x,
        y=y,
        z=z,
        color="Decision",
        color_discrete_map={
            "No Irrigation 🌿":"#2E8B57",
            "Irrigation Required 🌊":"#FF8C00"
        },
        title="3D Irrigation Pattern"
    )

    st.plotly_chart(fig3d,use_container_width=True)

# =====================================================
# TAB 3 — ADVANCED ANALYTICS
# =====================================================

with tabs[2]:

    df = pd.read_csv("irrigation_data.csv")

    # Crop-wise Boxplot
    st.subheader("🌾 Water Requirement by Crop")

    fig_crop = px.box(
        df,
        x="crop_type",
        y="Water_Amount",
        color="crop_type",
        color_discrete_sequence=px.colors.qualitative.Bold
    )

    st.plotly_chart(fig_crop,use_container_width=True)

    # Soil-wise Bar Chart
    st.subheader("🏜 Average Water by Soil Type")

    soil_avg = df.groupby("soil_type")["Water_Amount"].mean().reset_index()

    fig_soil = px.bar(
        soil_avg,
        x="soil_type",
        y="Water_Amount",
        color="soil_type",
        color_discrete_sequence=px.colors.qualitative.Pastel
    )

    st.plotly_chart(fig_soil,use_container_width=True)

    # Correlation Heatmap
    st.subheader("🔥 Correlation Heatmap")

    corr = df.select_dtypes(include=['float64','int64']).corr()

    fig_heat = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",  # coolwarm style
        title="Feature Correlation Matrix"
    )

    st.plotly_chart(fig_heat,use_container_width=True)