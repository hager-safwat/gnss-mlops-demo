"""
A small web API that serves the event detector.

Endpoints:
    GET  /health   -> is the service alive and is the model loaded?
    POST /predict  -> send 60 daily displacements, get the probability of an event

Run locally (from the project root, venv active):
    uvicorn app:app --app-dir src --port 8000
Then open http://127.0.0.1:8000/docs for an interactive page to try it.
"""

import os
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from model import WINDOW_LENGTH, EventDetectorCNN, preprocess

# Where the exported model file is. An environment variable lets Docker or Kubernetes
# point to another path without changing the code.
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "artifacts/model.pt"))

# Load the model ONCE when the server starts, not on every request (loading is slow).
checkpoint = torch.load(MODEL_PATH, map_location="cpu")
model = EventDetectorCNN(hidden_channels=checkpoint["hidden_channels"])
model.load_state_dict(checkpoint["state_dict"])
model.eval()  # inference mode
MODEL_VERSION = f"{checkpoint['registry_name']} v{checkpoint['registry_version']}"

app = FastAPI(title="GNSS slow-slip event detector", version="1.0")


class PredictRequest(BaseModel):
    """What a client must send. Pydantic rejects anything else with a clear 422 error."""

    displacements: list[float] = Field(
        min_length=WINDOW_LENGTH,
        max_length=WINDOW_LENGTH,
        description=f"Exactly {WINDOW_LENGTH} daily displacement values, in mm",
    )


class PredictResponse(BaseModel):
    """What the API returns."""

    event_probability: float
    event_detected: bool
    model_version: str


@app.get("/health")
def health():
    """Used by Docker and Kubernetes to check the service is up (Day 5 readiness probe)."""
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    # Same preprocessing as in training: one window -> shape (1, 60), mean removed
    window = np.array([request.displacements], dtype=np.float32)
    with torch.no_grad():
        probability = torch.sigmoid(model(preprocess(window))).item()
    return PredictResponse(
        event_probability=round(probability, 4),
        event_detected=probability > 0.5,  # same 0.5 threshold as the F1 in training
        model_version=MODEL_VERSION,
    )
