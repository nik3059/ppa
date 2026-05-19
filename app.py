from fastapi import FastAPI
from pydantic import BaseModel

import onnxruntime as ort
import numpy as np

import time

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest
)

from fastapi.responses import Response

# ====================================================
# FastAPI
# ====================================================

app = FastAPI(
    title="Industrial Failure Prediction API",
    version="1.0"
)

# ====================================================
# Prometheus metrics
# ====================================================

REQUEST_COUNT = Counter(
    "prediction_requests_total",
    "Total prediction requests"
)

PREDICTION_COUNT = Counter(
    "predicted_failures_total",
    "Total predicted failures"
)

LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction latency"
)

# ====================================================
# Load ONNX model
# ====================================================

session = ort.InferenceSession(
    "catboost_model.onnx"
)

input_name = session.get_inputs()[0].name

expected_features = session.get_inputs()[0].shape[1]

# ====================================================
# Request schema
# ====================================================

class SensorData(BaseModel):

    features: list[float]

# ====================================================
# Root
# ====================================================

@app.get("/")

def root():

    return {
        "message": "Industrial Failure Prediction API"
    }

# ====================================================
# Health
# ====================================================

@app.get("/health")

def health():

    return {
        "status": "ok"
    }

# ====================================================
# Metrics endpoint
# ====================================================

@app.get("/metrics")

def metrics():

    return Response(
        generate_latest(),
        media_type="text/plain"
    )

# ====================================================
# Prediction endpoint
# ====================================================

@app.post("/predict")

def predict(data: SensorData):

    start_time = time.time()

    REQUEST_COUNT.inc()

    try:

        values = np.array(
            [data.features],
            dtype=np.float32
        )

        # ============================================
        # Feature validation
        # ============================================

        if values.shape[1] != expected_features:

            return {
                "error": (
                    f"Expected {expected_features} "
                    f"features, got {values.shape[1]}"
                )
            }

        # ============================================
        # Prediction
        # ============================================

        prediction = session.run(
            None,
            {input_name: values}
        )

        predicted_class = int(
            prediction[0][0]
        )

        # ============================================
        # Failure counter
        # ============================================

        if predicted_class == 1:

            PREDICTION_COUNT.inc()

        # ============================================
        # Latency
        # ============================================

        latency = time.time() - start_time

        LATENCY.observe(latency)

        # ============================================
        # Response
        # ============================================

        return {
            "prediction": predicted_class,
            "latency_seconds": latency
        }

    except Exception as e:

        return {
            "error": str(e)
        }