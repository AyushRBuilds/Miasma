"""Restore the champion v1 Worli model (trial_06) into artifacts/worli/.

Loads the saved weights from `.tuner_cache/worli/worli_stl_cnn_bilstm_am/trial_06/checkpoint.weights.h5`,
rebuilds the exact v1 preprocessing pipeline (fast STL cache, strict Pearson |r| > 0.2,
16 features, window_size=7, batch_size=32), verifies the 2025 metrics (all days +
measured-only + naive persistence baseline), and saves:
  - artifacts/worli/model.keras
  - artifacts/worli/x_scaler.joblib
  - artifacts/worli/y_scaler.joblib
  - artifacts/worli/meta.json
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers, regularizers
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.seasonal import STL

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_data"
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
TUNER_TRIAL_DIR = (
    BASE_DIR / ".tuner_cache" / "worli" / "worli_stl_cnn_bilstm_am" / "trial_06"
)

STATION = "worli"
TARGET_COL = "PM2.5"
WINDOW_SIZE = 7
STL_PERIOD = 365
PEARSON_THRESHOLD = 0.2
TRAIN_END_YEAR = 2024
TEST_YEAR = 2025
SEED = 42
MISSING_TOKENS = {"", "none", "na", "n/a", "nan", "null", "-", "--", "..."}


@keras.utils.register_keras_serializable(package="mumbai_pm25", name="AttentionLayer")
class AttentionLayer(layers.Layer):
    """Exact same additive temporal attention layer used in training and main.py."""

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
        return tf.reduce_sum(inputs * weights, axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])

    def get_config(self):
        return super().get_config()


def build_v1_model(window_size: int, num_features: int, hp: dict) -> keras.Model:
    inputs = keras.Input(shape=(window_size, num_features), name="input_sequence")
    x = layers.Conv1D(
        filters=int(hp["conv_filters"]),
        kernel_size=int(hp["conv_kernel_size"]),
        padding="same",
        kernel_regularizer=regularizers.l2(float(hp["conv_l2"])),
        name="conv1d",
    )(inputs)
    if hp["conv_activation"] == "relu":
        x = layers.Activation("relu", name="conv_relu")(x)
    else:
        x = layers.LeakyReLU(negative_slope=0.1, name="conv_leaky_relu")(x)

    x = layers.Bidirectional(
        layers.LSTM(units=int(hp["bilstm_units"]), return_sequences=True),
        name="bilstm",
    )(x)
    x = layers.Dropout(rate=float(hp["dropout_rate"]), name="dropout")(x)
    x = AttentionLayer(name="attention")(x)
    outputs = layers.Dense(units=1, name="pm25_output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="stl_cnn_bilstm_am")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(hp["learning_rate"])),
        loss="mse",
        metrics=["mae"],
    )
    return model


def make_sequences(x_data: np.ndarray, y_data: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    x_seq, y_seq = [], []
    for i in range(window_size, len(x_data)):
        x_seq.append(x_data[i - window_size : i])
        y_seq.append(y_data[i])
    return np.asarray(x_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.float32)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse_ug_m3": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae_ug_m3": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def load_measured_test_mask(station: str, test_dates: pd.Series, year: int = TEST_YEAR) -> np.ndarray | None:
    raw_csv = RAW_DIR / f"{station}_{year}.csv"
    if not raw_csv.is_file():
        return None
    preview = pd.read_csv(raw_csv, header=None, nrows=30, dtype=str, keep_default_na=False)
    header_row = 0
    for idx, row in preview.iterrows():
        vals = {str(v).strip().lower() for v in row.tolist()}
        if "from date" in vals or "date from" in vals:
            header_row = int(idx)
            break
    raw_df = pd.read_csv(raw_csv, header=header_row, dtype=str, keep_default_na=False)
    date_col = next((c for c in raw_df.columns if str(c).strip().lower() in {"from date", "date from"}), None)
    pm_col = next((c for c in raw_df.columns if str(c).strip().lower().startswith("pm2.5")), None)
    if date_col is None or pm_col is None:
        return None
    parsed_dates = pd.to_datetime(raw_df[date_col], dayfirst=True, errors="coerce").dt.normalize()
    raw_pm = raw_df[pm_col].astype(str).str.strip().str.lower()
    valid_dates = set(parsed_dates[(parsed_dates.notna()) & (~raw_pm.isin(MISSING_TOKENS))])
    return np.array([d in valid_dates for d in pd.to_datetime(test_dates).dt.normalize()], dtype=bool)


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    weights_path = TUNER_TRIAL_DIR / "checkpoint.weights.h5"
    trial_json_path = TUNER_TRIAL_DIR / "trial.json"
    if not weights_path.is_file() or not trial_json_path.is_file():
        raise FileNotFoundError(f"v1 trial_06 files not found in {TUNER_TRIAL_DIR}")

    trial_data = json.loads(trial_json_path.read_text(encoding="utf-8"))
    hp = dict(trial_data["hyperparameters"]["values"])
    hp["window_size"] = WINDOW_SIZE
    hp["batch_size"] = 32

    df = pd.read_csv(DATA_DIR / f"{STATION}_daily_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    train_mask_full = df["date"].dt.year <= TRAIN_END_YEAR
    stl_cache = DATA_DIR / f"{STATION}_stl_fast_cache.csv"
    if stl_cache.is_file():
        stl_df = pd.read_csv(stl_cache)[["trend", "seasonal", "resid"]]
        print(f"Loaded cached fast STL features from {stl_cache}")
    else:
        values = df[TARGET_COL].to_numpy(dtype=np.float64)
        t_end = int(train_mask_full.sum())
        train_stl = STL(values[:t_end], period=STL_PERIOD, robust=True).fit()
        trend = np.empty(len(values))
        seasonal = np.empty(len(values))
        resid = np.empty(len(values))
        trend[:t_end], seasonal[:t_end], resid[:t_end] = train_stl.trend, train_stl.seasonal, train_stl.resid
        tmpl = train_stl.seasonal[-STL_PERIOD:]
        last_t = float(train_stl.trend[-1])
        for off in range(len(values) - t_end):
            idx = t_end + off
            trend[idx] = last_t
            seasonal[idx] = float(tmpl[off % STL_PERIOD])
            resid[idx] = float(values[idx]) - last_t - seasonal[idx]
        stl_df = pd.DataFrame({"trend": trend, "seasonal": seasonal, "resid": resid})

    df = pd.concat([df, stl_df], axis=1)
    for lag in range(1, WINDOW_SIZE + 1):
        df[f"{TARGET_COL}_lag{lag}"] = df[TARGET_COL].shift(lag)
    df = df.dropna().reset_index(drop=True)

    train_df = df[df["date"].dt.year <= TRAIN_END_YEAR].reset_index(drop=True)
    test_df = df[df["date"].dt.year == TEST_YEAR].reset_index(drop=True)

    # Strict Pearson |r| > 0.2 on train only (exact v1 feature set, 16 features).
    candidate_cols = [c for c in train_df.columns if c not in {"date", TARGET_COL}]
    correlations: dict[str, float] = {}
    feature_cols: list[str] = []
    for col in candidate_cols:
        r_val = 0.0 if train_df[col].std(ddof=0) == 0 else float(train_df[col].corr(train_df[TARGET_COL]))
        if np.isnan(r_val):
            r_val = 0.0
        correlations[col] = round(r_val, 6)
        if abs(r_val) > PEARSON_THRESHOLD:
            feature_cols.append(col)

    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    x_train_scaled = x_scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=np.float64))
    y_train_scaled = y_scaler.fit_transform(train_df[[TARGET_COL]].to_numpy(dtype=np.float64)).ravel()
    x_test_scaled = x_scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float64))
    y_test_scaled = y_scaler.transform(test_df[[TARGET_COL]].to_numpy(dtype=np.float64)).ravel()

    x_train_seq, _ = make_sequences(x_train_scaled, y_train_scaled, WINDOW_SIZE)
    x_test_padded = np.vstack([x_train_scaled[-WINDOW_SIZE:], x_test_scaled])
    y_test_padded = np.concatenate([y_train_scaled[-WINDOW_SIZE:], y_test_scaled])
    x_test_seq, y_test_seq = make_sequences(x_test_padded, y_test_padded, WINDOW_SIZE)

    model = build_v1_model(WINDOW_SIZE, len(feature_cols), hp)
    model.load_weights(weights_path)

    y_pred = y_scaler.inverse_transform(model.predict(x_test_seq, verbose=0).reshape(-1, 1)).ravel()
    y_true = y_scaler.inverse_transform(y_test_seq.reshape(-1, 1)).ravel()
    y_naive = test_df[f"{TARGET_COL}_lag1"].to_numpy(dtype=np.float64)

    metrics_all = compute_metrics(y_true, y_pred)
    naive_all = compute_metrics(y_true, y_naive)

    print(f"\n=== RESTORED V1 CHAMPION ({STATION.upper()} {TEST_YEAR}) — All {len(y_true)} Days (µg/m³) ===")
    print(f"  Model : RMSE={metrics_all['rmse_ug_m3']:.4f}, MAE={metrics_all['mae_ug_m3']:.4f}, R²={metrics_all['r2']:.4f}")
    print(f"  Naive : RMSE={naive_all['rmse_ug_m3']:.4f}, MAE={naive_all['mae_ug_m3']:.4f}, R²={naive_all['r2']:.4f}")

    measured_mask = load_measured_test_mask(STATION, test_df["date"], year=TEST_YEAR)
    metrics_measured = None
    naive_measured = None
    if measured_mask is not None and measured_mask.sum() > 0:
        metrics_measured = compute_metrics(y_true[measured_mask], y_pred[measured_mask])
        naive_measured = compute_metrics(y_true[measured_mask], y_naive[measured_mask])
        print(f"\n=== Measured-Only {int(measured_mask.sum())}/{len(y_true)} Days (µg/m³) ===")
        print(
            f"  Model : RMSE={metrics_measured['rmse_ug_m3']:.4f}, "
            f"MAE={metrics_measured['mae_ug_m3']:.4f}, R²={metrics_measured['r2']:.4f}"
        )
        print(
            f"  Naive : RMSE={naive_measured['rmse_ug_m3']:.4f}, "
            f"MAE={naive_measured['mae_ug_m3']:.4f}, R²={naive_measured['r2']:.4f}"
        )

    out_dir = ARTIFACTS_DIR / STATION
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "model.keras")
    joblib.dump(x_scaler, out_dir / "x_scaler.joblib")
    joblib.dump(y_scaler, out_dir / "y_scaler.joblib")

    meta = {
        "station": STATION,
        "architecture": "STL-CNN-BiLSTM-AM",
        "paper_reference": "Sreenivasulu & Rayalu (2024), Asian J. Atmos. Environ. 18:25",
        "restored_from": "v1_trial_06",
        "target": TARGET_COL,
        "feature_cols": feature_cols,
        "feature_count": len(feature_cols),
        "window_size": WINDOW_SIZE,
        "stl_period": STL_PERIOD,
        "stl_mode": "fast",
        "keep_all_stl": False,
        "pearson_threshold": PEARSON_THRESHOLD,
        "train_years": f"{int(train_df['date'].dt.year.min())}-{TRAIN_END_YEAR}",
        "test_year": str(TEST_YEAR),
        "train_samples": int(len(x_train_seq)),
        "test_samples": int(len(x_test_seq)),
        "metrics": metrics_all,
        "naive_persistence_baseline": naive_all,
        "metrics_measured_only": metrics_measured,
        "naive_persistence_measured_only": naive_measured,
        "best_hyperparameters": hp,
        "pearson_correlations_train": correlations,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nRestored champion v1 artifacts into {out_dir}")


if __name__ == "__main__":
    main()
