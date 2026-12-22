"""Step 3: a small demonstration interface for the trained model."""

import joblib
import pandas as pd
import streamlit as st

from src.common import MODEL_PATH, FEATURES

st.set_page_config(page_title="Machine failure demo", page_icon="🔧")
st.title("Machine failure risk: teaching demo")
st.caption("Based on synthetic AI4I data. This probability is not a calibrated industrial safety score.")

if not MODEL_PATH.exists():
    st.error("Train the model first: python -m src.train")
    st.stop()

artifact = joblib.load(MODEL_PATH)  # Load only a model file you created and trust.
quality = st.selectbox("Product quality type", ["L", "M", "H"])
air = st.number_input("Air temperature (K)", value=300.0, min_value=250.0, max_value=350.0)
process = st.number_input("Process temperature (K)", value=310.0, min_value=250.0, max_value=360.0)
speed = st.number_input("Rotational speed (rpm)", value=1500, min_value=0, max_value=5000)
torque = st.number_input("Torque (Nm)", value=40.0, min_value=0.0, max_value=150.0)
wear = st.number_input("Tool wear (min)", value=100, min_value=0, max_value=500)

if st.button("Estimate failure risk"):
    row = pd.DataFrame([{
        "Type": quality,
        "Air temperature [K]": air,
        "Process temperature [K]": process,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }])[FEATURES]
    probability = float(artifact["model"].predict_proba(row)[0, 1])
    st.metric("Model-estimated failure probability", f"{probability:.1%}")
    st.write("Above the demonstration threshold" if probability >= artifact["threshold"]
             else "Below the demonstration threshold")
    st.info("A model output is not a maintenance instruction. Check physical measurements and plant procedures.")
