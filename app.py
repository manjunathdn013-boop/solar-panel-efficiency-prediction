

import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load trained model
model = joblib.load("solar_efficiency_model.pkl")

st.set_page_config(
    page_title="Solar Panel Efficiency Prediction",
    page_icon="☀️",
    layout="wide"
)

st.title("☀️ Solar Panel Efficiency Prediction")
st.write("Machine Learning Based Predictive System")

# Navigation
tab1, tab2 = st.tabs(["📊 Data Analysis Dashboard", "🔮 Efficiency Prediction"])

# ---------------------------------
# TAB 1: DATA ANALYSIS
# ---------------------------------

with tab1:

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", "2,963")
    col2.metric("Input Parameters", "7")
    col3.metric("Target Variable", "Efficiency (%)")

    st.info(
        "Dataset period: July 2018 | "
        "Two suspicious records were excluded during cleaning."
    )

    st.subheader("Input Parameters")

    parameter_data = pd.DataFrame({
        "Parameter": [
            "Max Power",
            "Open Circuit Voltage",
            "Short Circuit Current",
            "Panel Temperature",
            "Plane of Array",
            "Humidity",
            "Air Temperature"
        ]
    })

    st.dataframe(parameter_data, use_container_width=True, hide_index=True)

    # Statistical Analysis
    st.header("Statistical Analysis")

    stats = pd.DataFrame({
        "Mean": [
            148.808620, 36.120605, 5.466459,
            45.955226, 587.472202, 47.494296, 27.093459
        ],
        "Minimum": [
            2.211, 7.12278, 0.092717,
            18.283394, 3.618814, 6.36, 6.74
        ],
        "Maximum": [
            432.832, 47.5159, 10.7203,
            62.319229, 1110.119365, 87.38, 34.54
        ]
    }, index=[
        "Max Power",
        "Open Circuit Voltage",
        "Short Circuit Current",
        "Panel Temperature",
        "Plane of Array",
        "Humidity",
        "Air Temperature"
    ])

    st.dataframe(stats, use_container_width=True)

    # Correlation Analysis
    st.header("Correlation Analysis")

    corr = pd.DataFrame([
        [1, .248, .993, .902, .952, -.284, .215],
        [.248, 1, .187, .015, .153, .190, -.282],
        [.993, .187, 1, .916, .958, -.296, .233],
        [.902, .015, .916, 1, .925, -.526, .517],
        [.952, .153, .958, .925, 1, -.308, .239],
        [-.284, .190, -.296, -.526, -.308, 1, -.829],
        [.215, -.282, .233, .517, .239, -.829, 1]
    ], columns=[
        "Max Power", "Open Voltage", "Short Current",
        "Panel Temp", "POA", "Humidity", "Air Temp"
    ], index=[
        "Max Power", "Open Voltage", "Short Current",
        "Panel Temp", "POA", "Humidity", "Air Temp"
    ])

    st.dataframe(
        corr.style.background_gradient(
            cmap="coolwarm",
            vmin=-1,
            vmax=1
        ).format("{:.3f}"),
        use_container_width=True
    )

    st.write(
        "Observation: Max Power and Short Circuit Current "
        "show a strong positive correlation (0.993)."
    )

    # Feature Importance
    st.header("Feature Importance")

    importance = pd.DataFrame({
        "Parameter": [
            "Max Power",
            "Plane of Array",
            "Short Circuit Current",
            "Open Circuit Voltage",
            "Humidity",
            "Panel Temperature",
            "Air Temperature"
        ],
        "Importance (%)": [
            38.30, 28.41, 20.36, 9.97, 2.06, 0.70, 0.21
        ]
    })

    st.bar_chart(
        importance.set_index("Parameter"),
        horizontal=True
    )

    st.dataframe(importance, use_container_width=True, hide_index=True)

    # Model Comparison
    st.header("Machine Learning Model Comparison")

    comparison = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Random Forest",
            "Gradient Boosting"
        ],
        "R2 Score": [
            0.6542, 0.5524, 0.6334
        ],
        "MAE": [
            0.006710, 0.005015, 0.005543
        ],
        "RMSE": [
            0.023968, 0.027269, 0.024677
        ]
    })

    st.dataframe(comparison, use_container_width=True, hide_index=True)

    st.write(
        "Linear Regression achieved the highest R2 score "
        "and lowest RMSE among the three evaluated models."
    )

    # Formula Analysis
    st.header("Efficiency Formula Analysis")

    st.latex(
        r"Efficiency \\approx "
        r"\\frac{Max\\ Power}{Plane\\ of\\ Array}"
        r"\\times 0.613493"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Formula R2", "0.99999950")
    col2.metric("Formula MAE", "0.00002495")
    col3.metric("Formula RMSE", "0.00002894")

    st.warning(
        "Important finding: The dataset's efficiency target "
        "appears to be almost formula-derived. Therefore, "
        "these results do not establish independent real-world "
        "prediction performance."
    )

# ---------------------------------
# TAB 2: PREDICTION
# ---------------------------------

with tab2:

    st.header("Solar Panel Efficiency Prediction")

    st.subheader("Enter Solar Panel Parameters")

    max_power = st.number_input(
        "Max Power", value=300.0
    )

    open_voltage = st.number_input(
        "Open Circuit Voltage", value=36.0
    )

    short_current = st.number_input(
        "Short Circuit Current", value=8.0
    )

    temperature = st.number_input(
        "Panel Temperature", value=30.0
    )

    solar_irradiance = st.number_input(
        "Plane of Array", value=500.0
    )

    humidity = st.number_input(
        "Humidity", value=60.0
    )

    air_temp = st.number_input(
        "Air Temperature", value=30.0
    )

    if st.button("Predict Efficiency"):

        input_data = np.array([[
            max_power,
            open_voltage,
            short_current,
            temperature,
            solar_irradiance,
            humidity,
            air_temp
        ]])

        prediction = model.predict(input_data)[0]

        st.success(
            f"Predicted Efficiency: {prediction:.4f}"
        )

        st.info(
            "This is a model estimate based on the "
            "training dataset."
        )

st.divider()

st.caption(
    "Solar Panel Efficiency Prediction | "
    "Machine Learning Based Data Analytics Project"
)
