import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("rf_esg_model.pkl")

st.set_page_config(
    page_title="ESG Risk Prediction",
    layout="centered"
)

st.title("📊 ESG Risk Score Prediction")

st.write(
    "This application predicts **Total ESG Risk Score** using a trained "
    "Random Forest model based on **Environment Risk Score** and "
    "**Governance Risk Score**."
)

# User input
env_score = st.number_input(
    "Environment Risk Score",
    min_value=0.0,
    max_value=1000.0,
    value=20.0
)

gov_score = st.number_input(
    "Governance Risk Score",
    min_value=0.0,
    max_value=1000.0,
    value=20.0
)

# Prediction
if st.button("Predict ESG Risk Score"):
    X_input = np.array([[env_score, gov_score]])
    prediction = model.predict(X_input)[0]

    st.success(f"Predicted Total ESG Risk Score: **{prediction:.2f}**")
