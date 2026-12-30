"""FastAPI serving backend for Mumbai STL-CNN-BiLSTM-AM PM2.5 forecasting models.

Dynamically discovers and loads all valid station artifact folders under
`artifacts/<station_id>/` at startup using FastAPI lifespan.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from keras import layers
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("mumbai_pm25_api")

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REQUIRED_ARTIFACT_FILES = ("model.keras", "x_scaler.joblib", "y_scaler.joblib", "meta.json")

# Global registry: station_id -> {"model", "x_scaler", "y_scaler", "meta"}
STATION_REGISTRY: dict[str, dict[str, Any]] = {}


@keras.utils.register_keras_serializable(package="mumbai_pm25", name="AttentionLayer")
class AttentionLayer(layers.Layer):
    """Exact same additive temporal attention layer used during training."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True

    def build(self, input_shape):
        feature_dim = int(input_shape[-1])
        self.W = self.add_weight(
            name="att_weight",
            shape=(feature_dim, 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="att_bias",
            shape=(1,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        score = tf.tanh(tf.matmul(inputs, self.W) + self.b)
        weights = tf.nn.softmax(score, axis=1)
        context = tf.reduce_sum(inputs * weights, axis=1)
        return context

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])

    def get_config(self):
        return super().get_config()


def load_all_stations(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, dict[str, Any]]:
    """Scan artifacts/<station_id>/ and load every complete, valid station bundle."""
    registry: dict[str, dict[str, Any]] = {}
    if not artifacts_dir.exists():
        logger.warning("Artifacts directory does not exist yet: %s", artifacts_dir)
        return registry

    for station_dir in sorted(p for p in artifacts_dir.iterdir() if p.is_dir()):
        station_id = station_dir.name.lower()
        missing = [f for f in REQUIRED_ARTIFACT_FILES if not (station_dir / f).is_file()]
        if missing:
            logger.info(
                "Skipping '%s' (missing artifact files: %s)", station_id, ", ".join(missing)
            )
            continue

        try:
            meta = json.loads((station_dir / "meta.json").read_text(encoding="utf-8"))
            if "feature_cols" not in meta or not isinstance(meta["feature_cols"], list):
                raise ValueError("meta.json must contain a 'feature_cols' list.")

            model = keras.models.load_model(
                station_dir / "model.keras",
                custom_objects={"AttentionLayer": AttentionLayer},
                compile=False,
            )
            x_scaler = joblib.load(station_dir / "x_scaler.joblib")
            y_scaler = joblib.load(station_dir / "y_scaler.joblib")

            registry[station_id] = {
                "model": model,
                "x_scaler": x_scaler,
                "y_scaler": y_scaler,
                "meta": meta,
            }
            logger.info(
                "Loaded station '%s' (%d features, window=%s)",
                station_id,
                len(meta["feature_cols"]),
                meta.get("window_size", 7),
            )
        except Exception as exc:
            logger.error("Failed to load station '%s': %s", station_id, exc)

    return registry


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATION_REGISTRY.clear()
    STATION_REGISTRY.update(load_all_stations(ARTIFACTS_DIR))
    logger.info("Startup complete. Loaded stations: %s", sorted(STATION_REGISTRY.keys()))
    yield
    STATION_REGISTRY.clear()


app = FastAPI(
    title="Mumbai PM2.5 Forecasting API",
    description="STL-CNN-BiLSTM-AM daily PM2.5 forecasting service across Mumbai CPCB stations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    station: str = Field(..., examples=["worli"], description="Station folder ID under artifacts/")
    last_7_days: list[dict[str, float]] = Field(
        ...,
        min_length=7,
        max_length=7,
        description="Chronological list of the last 7 daily feature dictionaries.",
    )


class PredictResponse(BaseModel):
    station: str
    target: str
    predicted_value: float
    predicted_pm25_ug_m3: float
    expected_features_count: int


@app.get("/")
def health_check() -> dict[str, Any]:
    stations = sorted(STATION_REGISTRY.keys())
    return {
        "status": "ok",
        "loaded_stations": stations,
        "station_count": len(stations),
    }


@app.get("/stations")
def list_stations() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for station_id in sorted(STATION_REGISTRY.keys()):
        meta = STATION_REGISTRY[station_id]["meta"]
        feature_cols = meta["feature_cols"]
        result[station_id] = {
            "target": meta.get("target", "PM2.5"),
            "required_features": feature_cols,
            "feature_count": len(feature_cols),
            "window_size": int(meta.get("window_size", 7)),
            "train_years": meta.get("train_years"),
            "test_year": meta.get("test_year"),
            "metrics": meta.get("metrics"),
        }
    return {"stations": result}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    station_id = payload.station.strip().lower()
    bundle = STATION_REGISTRY.get(station_id)
    if bundle is None:
        available = sorted(STATION_REGISTRY.keys())
        raise HTTPException(
            status_code=404,
            detail=f"Station '{station_id}' is not loaded. Available stations: {available}",
        )

    meta = bundle["meta"]
    feature_cols: list[str] = meta["feature_cols"]
    window_size = int(meta.get("window_size", 7))

    if len(payload.last_7_days) < window_size:
        raise HTTPException(
            status_code=422,
            detail=f"Expected at least {window_size} daily records, got {len(payload.last_7_days)}.",
        )

    # Use the most recent `window_size` days (supports tuned window_size in 3..7).
    window_records = payload.last_7_days[-window_size:]

    rows: list[list[float]] = []
    for day_idx, day_features in enumerate(window_records, start=1):
        missing_keys = [col for col in feature_cols if col not in day_features]
        if missing_keys:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Day {day_idx} is missing required feature(s): {missing_keys}. "
                    f"Expected features: {feature_cols}"
                ),
            )
        row = [float(day_features[col]) for col in feature_cols]
        if not np.all(np.isfinite(row)):
            raise HTTPException(
                status_code=422,
                detail=f"Day {day_idx} contains non-finite value(s) (NaN or Inf).",
            )
        rows.append(row)

    x_raw = np.asarray(rows, dtype=np.float64)
    x_scaled = bundle["x_scaler"].transform(x_raw)
    x_input = x_scaled.reshape(1, window_size, len(feature_cols)).astype(np.float32)

    y_pred_scaled = bundle["model"].predict(x_input, verbose=0).reshape(-1, 1)
    y_pred = float(bundle["y_scaler"].inverse_transform(y_pred_scaled)[0, 0])

    target_name = str(meta.get("target", "PM2.5"))
    return PredictResponse(
        station=station_id,
        target=target_name,
        predicted_value=round(y_pred, 2),
        predicted_pm25_ug_m3=round(y_pred, 2),
        expected_features_count=len(feature_cols),
    )
