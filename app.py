import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the trained model
model = joblib.load('tuned_random_forest_model.pkl')

st.title("Predict or Depart: Churn Forecast Engine")

# Recreate input widgets
tenure = st.slider("Tenure (months)", 0, 72, 1)
fiber = st.selectbox("Fiber Optic Service", [("No", 0), ("Yes", 1)])
contract = st.selectbox("Contract Type", [("Month-to-month", 0), ("Two year", 1)])

if st.button("Predict Churn"):
    # Prepare input vector matching model's expected 31 features
    input_data = np.zeros((1, 31))
    input_data[0, 1] = fiber[1]
    input_data[0, 3] = contract[1]
    input_data[0, 15] = tenure

    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    if prediction[0] == 1:
        st.error(f"High Risk: Yes ({prediction_proba[0][1]*100:.1f}% probability)")
    else:
        st.success(f"Low Risk: No ({prediction_proba[0][0]*100:.1f}% confidence)")
