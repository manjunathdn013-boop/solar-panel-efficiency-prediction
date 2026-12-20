
import streamlit as st
import joblib
import numpy as np

model = joblib.load("solar_efficiency_model.pkl")

st.title("Solar Panel Efficiency Prediction")
st.write("Machine Learning Based Predictive System")

st.subheader("Enter Solar Panel Parameters")

max_power = st.number_input("Max Power", value=300.0)
open_voltage = st.number_input("Open Circuit Voltage", value=36.0)
short_current = st.number_input("Short Circuit Current", value=8.0)
temperature = st.number_input("Temperature", value=30.0)
solar_irradiance = st.number_input("Plane of Array", value=500.0)
humidity = st.number_input("Humidity", value=60.0)
air_temp = st.number_input("Air Temperature", value=30.0)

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

    st.success(f"Predicted Efficiency: {prediction:.4f}")
