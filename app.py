"""
app.py

Streamlit web app: a simple form where a user enters their details
and gets a predicted insurance charge back instantly.

Run locally with:  streamlit run app.py
"""

import sys
import os

import joblib
import pandas as pd
import streamlit as st

# Allow importing predict_charge from src/
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import predict_charge  # noqa: E402


@st.cache_resource
def load_artifacts():
    """
    Load model + preprocessor once and cache them across reruns,
    so Streamlit doesn't reload from disk on every user interaction.
    """
    model = joblib.load("models/model.pkl")
    preprocessor = joblib.load("models/preprocessor.pkl")
    return model, preprocessor


def main():
    st.set_page_config(page_title="Insurance Charge Predictor", page_icon="💰")

    st.title("💰 Medical Insurance Charge Predictor")
    st.write(
        "Estimate annual medical insurance charges based on personal details. "
        "Built with a Linear Regression model trained on the Kaggle "
        "Medical Cost Personal Datasets."
    )

    model, preprocessor = load_artifacts()

    # --- input form ---
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.slider("Age", min_value=18, max_value=100, value=30)
            bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
            children = st.number_input("Number of children", min_value=0, max_value=10, value=0, step=1)

        with col2:
            sex = st.selectbox("Sex", ["male", "female"])
            smoker = st.selectbox("Smoker", ["no", "yes"])
            region = st.selectbox(
                "Region", ["southwest", "southeast", "northwest", "northeast"]
            )

        submitted = st.form_submit_button("Predict Charge")

    if submitted:
        prediction = predict_charge(
            model, preprocessor,
            age=age, sex=sex, bmi=bmi,
            children=children, smoker=smoker, region=region
        )

        st.success(f"### Estimated Annual Charge: ${prediction:,.2f}")

        if smoker == "yes":
            st.info(
                "ℹ️ Note: this model tends to **underpredict** charges for smokers, "
                "since smoking has a non-linear interaction with BMI/age that plain "
                "Linear Regression can't fully capture. Treat this estimate as a "
                "conservative lower bound for smokers."
            )

    st.divider()
    st.caption(
        "Model: Linear Regression | R² ≈ 0.74 | MAE ≈ $4,280 on held-out test data. "
        "Built as an end-to-end ML pipeline: data validation → preprocessing → "
        "training → evaluation → deployment."
    )


if __name__ == "__main__":
    main()
