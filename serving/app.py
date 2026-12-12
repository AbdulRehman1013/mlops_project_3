"""FastAPI model serving application for the trained Iris classifier."""

import os
import socket
from pathlib import Path
from typing import List
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/app/artifacts/iris_model.joblib"))

app = FastAPI(title="Iris Classifier Serving API", version="1.0.0")
_model_bundle = joblib.load(MODEL_PATH)
_model = _model_bundle["model"]
_target_names: List[str] = _model_bundle["target_names"]


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., example=5.1)
    sepal_width: float = Field(..., example=3.5)
    petal_length: float = Field(..., example=1.4)
    petal_width: float = Field(..., example=0.2)


def get_pod_name() -> str:
    return os.environ.get("HOSTNAME", socket.gethostname())


@app.get("/health")
def health() -> dict:
    return {
        "status": "healthy",
        "pod_name": get_pod_name(),
        "model_loaded": _model is not None,
    }


@app.post("/predict")
def predict(features: IrisFeatures) -> dict:
    X = [
        [
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width,
        ]
    ]
    pred_idx = int(_model.predict(X)[0])
    probs = _model.predict_proba(X)[0].tolist()
    return {
        "prediction_index": pred_idx,
        "prediction_label": _target_names[pred_idx],
        "probabilities": {
            name: round(float(prob), 4) for name, prob in zip(_target_names, probs)
        },
        "pod_name": get_pod_name(),
    }
