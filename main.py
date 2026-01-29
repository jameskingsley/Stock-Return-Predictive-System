from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import time
from schemas import StockFeatures
from monitoring import init_clearml_service
from pathlib import Path

# App setup
app = FastAPI(title="Stock Return Prediction API")

# ClearML initialization
task, logger = init_clearml_service()

# Load model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "notebooks" / "ensemble_feature_engineered_model.pkl"

model = joblib.load(MODEL_PATH)

INFERENCE_COUNTER = 0

# Health check
@app.get("/")
def health_check():
    return {"status": "API is running"}

# Prediction endpoint
@app.post("/predict")
def predict(data: StockFeatures):
    global INFERENCE_COUNTER
    start_time = time.time()

    try:
        # Convert input (8 features)
        features = np.array(data.features, dtype=np.float32).reshape(1, -1)

        if features.shape[1] != 8:
            raise ValueError("Expected exactly 8 input features")

        # Prediction
        prediction = float(model.predict(features)[0])
        latency = time.time() - start_time

        # ClearML logging
        logger.report_scalar(
            title="Inference",
            series="Prediction",
            value=prediction,
            iteration=INFERENCE_COUNTER
        )

        logger.report_scalar(
            title="Inference",
            series="Latency_sec",
            value=latency,
            iteration=INFERENCE_COUNTER
        )

        logger.report_histogram(
            title="Prediction Distribution",
            series="Returns",
            values=[prediction],
            iteration=INFERENCE_COUNTER
        )

        direction = 1 if prediction > 0 else -1
        logger.report_scalar(
            title="Prediction Direction",
            series="Up_vs_Down",
            value=direction,
            iteration=INFERENCE_COUNTER
        )

        INFERENCE_COUNTER += 1

        return {
            "prediction": prediction,
            "latency_sec": latency
        }

    except Exception as e:
        logger.report_text(f"Inference error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


