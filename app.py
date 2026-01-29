import streamlit as st
import requests
import time

API_URL =API_URL = "https://your-fastapi-service.onrender.com/predict"

FEATURE_NAMES = [
    "adj_close",
    "close",
    "high",
    "low",
    "open",
    "volume",
    "SMA_20",
    "SMA_50"
]

st.set_page_config(
    page_title="Stock Return Prediction System",
    page_icon="",
    layout="centered"
)

st.title(" Stock Return Prediction System")
st.caption("Feature-engineered ensemble model with live monitoring")

st.markdown("---")

# Input section
st.subheader(" Input Features")

features = []
for name in FEATURE_NAMES:
    value = st.number_input(
        label=name,
        value=0.0,
        format="%.6f"
    )
    features.append(value)

st.markdown("---")

# Predict button
if st.button("Predict Return", use_container_width=True):
    with st.spinner("Running inference..."):
        start = time.time()
        response = requests.post(
            API_URL,
            json={"features": features}
        )
        elapsed = time.time() - start

    if response.status_code == 200:
        result = response.json()
        prediction = result["prediction"]

        st.success("Prediction successful")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label=" Predicted Return",
                value=f"{prediction:.5f}"
            )

        with col2:
            direction = " UP" if prediction > 0 else " DOWN"
            st.metric(
                label="Prediction Direction",
                value=direction
            )

        st.caption(f"Inference latency: {elapsed:.4f} seconds")

    else:
        st.error(f"Prediction failed: {response.text}")

