"""Fair, strictly holdout-clean 2x2 showdown on Worli (2025 untouched test set).

Compares ALL models on the exact same 364-day 2025 test set (2025-01-01 to 2025-12-30)
and 323 measured-only days using the exact same 7x16 past input window (t-7..t-1):
  - Naive Persistence (y_hat[t] = y[t-1])
  - XGBoost (raw) vs. XGBoost (delta)
  - STL-CNN-BiLSTM-AM (raw) vs. STL-CNN-BiLSTM-AM (delta)   [3-seed ensemble]
  - Blended Ensemble: XGBoost (delta) + STL-CNN-BiLSTM-AM (delta)
    (both fixed 50/50 and weight learned strictly on 2024 internal val predictions)

Strict protocol (NO model peeks at 2025 for early stopping or ensembling):
  1. Stage 1 (Model selection): Train on 2021-2023, validate/early-stop on 2024.
     Record optimal n_estimators (XGBoost) or epochs (DL) and 2024 val predictions.
  2. Stage 2 (Final refit): Fit scalers and retrain on full 2021-2024 for the selected
     iteration/epoch count, then predict the untouched 2025 test set ONCE.

Note: `data/worli_stl_fast_cache.csv` fits STL on 2021-2024 only and projects causally
onto 2025, so 2025 never enters STL decomposition either.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers, regularizers
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_data"
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = BASE_DIR / "plots"

STATION = "worli"
TARGET_COL = "PM2.5"
MAX_LAG = 7
TRAIN_END_YEAR = 2024
VAL_YEAR = 2024
TEST_YEAR = 2025
SEEDS = (42, 7, 123)
MISSING_TOKENS = {"", "none", "na", "n/a", "nan", "null", "-", "--", "..."}


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


@keras.utils.register_keras_serializable(package="mumbai_pm25", name="AttentionLayer")
class AttentionLayer(layers.Layer):
    """Exact same additive temporal attention layer used in 02_train_model.py."""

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


def build_hybrid_model(window_size: int, num_features: int, hp: dict) -> keras.Model:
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
    )
    return model


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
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


def make_3d_windows(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    dates: pd.Series,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    """Build strictly causal 3D windows: x[i-window:i] -> target y[i], base y[i-1]."""
    xs, ys, bases, ds = [], [], [], []
    for i in range(window, len(x_raw)):
        xs.append(x_raw[i - window : i])
        ys.append(y_raw[i])
        bases.append(y_raw[i - 1])
        ds.append(dates.iloc[i])
    return (
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        np.asarray(bases, dtype=np.float64),
        pd.Series(ds).reset_index(drop=True),
    )


def scale_3d(x_train: np.ndarray, x_other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit MinMaxScaler strictly on training rows (2D flattened across time axis) and transform."""
    n_tr, w, f = x_train.shape
    scaler = MinMaxScaler()
    scaler.fit(x_train.reshape(n_tr * w, f))
    tr_s = scaler.transform(x_train.reshape(n_tr * w, f)).reshape(n_tr, w, f).astype(np.float32)
    ot_s = scaler.transform(x_other.reshape(len(x_other) * w, f)).reshape(len(x_other), w, f).astype(np.float32)
    return tr_s, ot_s


def fit_eval_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    b_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    b_va: np.ndarray,
    X_full: np.ndarray,
    y_full: np.ndarray,
    b_full: np.ndarray,
    X_te: np.ndarray,
    b_te: np.ndarray,
    params: dict,
    delta: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    t_tr = y_tr - b_tr if delta else y_tr
    t_va = y_va - b_va if delta else y_va
    t_full = y_full - b_full if delta else y_full

    es = XGBRegressor(
        n_estimators=1500,
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
        **params,
    )
    es.fit(X_tr, t_tr, eval_set=[(X_va, t_va)], verbose=False)
    best_n = max(20, int(es.best_iteration) + 1)
    val_pred = es.predict(X_va) + (b_va if delta else 0.0)

    final = XGBRegressor(n_estimators=best_n, random_state=42, n_jobs=-1, **params)
    final.fit(X_full, t_full, verbose=False)
    test_pred = final.predict(X_te) + (b_te if delta else 0.0)
    return val_pred.astype(np.float64), test_pred.astype(np.float64), best_n


def fit_eval_hybrid(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    b_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    b_va: np.ndarray,
    X_full: np.ndarray,
    y_full: np.ndarray,
    b_full: np.ndarray,
    X_te: np.ndarray,
    b_te: np.ndarray,
    hp: dict,
    delta: bool,
    max_epochs: int = 120,
    patience: int = 20,
) -> tuple[np.ndarray, np.ndarray, list[int], list[np.ndarray]]:
    """Train 3 seeds using internal 2024 val early stopping, then refit on 2021-2024."""
    window = X_tr.shape[1]
    n_feat = X_tr.shape[2]
    batch_size = int(hp["batch_size"])

    X_tr_s, X_va_s = scale_3d(X_tr, X_va)
    X_full_s, X_te_s = scale_3d(X_full, X_te)

    t_tr_raw = (y_tr - b_tr if delta else y_tr).reshape(-1, 1)
    t_va_raw = (y_va - b_va if delta else y_va).reshape(-1, 1)
    t_full_raw = (y_full - b_full if delta else y_full).reshape(-1, 1)

    y_scaler_val = StandardScaler() if delta else MinMaxScaler()
    t_tr_s = y_scaler_val.fit_transform(t_tr_raw).ravel().astype(np.float32)
    t_va_s = y_scaler_val.transform(t_va_raw).ravel().astype(np.float32)

    y_scaler_full = StandardScaler() if delta else MinMaxScaler()
    t_full_s = y_scaler_full.fit_transform(t_full_raw).ravel().astype(np.float32)

    val_preds = []
    test_preds = []
    best_epochs = []

    mode_label = "delta" if delta else "raw"
    for seed in SEEDS:
        # Stage 1: 2021-2023 -> early stop on 2024
        set_seeds(seed)
        m_val = build_hybrid_model(window, n_feat, hp)
        cb = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        )
        hist = m_val.fit(
            X_tr_s,
            t_tr_s,
            validation_data=(X_va_s, t_va_s),
            epochs=max_epochs,
            batch_size=batch_size,
            shuffle=False,
            callbacks=[cb],
            verbose=0,
        )
        val_losses = hist.history["val_loss"]
        best_ep = int(np.argmin(val_losses)) + 1
        best_epochs.append(best_ep)

        vp_s = m_val.predict(X_va_s, verbose=0).reshape(-1, 1)
        vp = y_scaler_val.inverse_transform(vp_s).ravel() + (b_va if delta else 0.0)
        val_preds.append(vp.astype(np.float64))

        # Stage 2: Refit on full 2021-2024 for exactly best_ep epochs (never seeing 2025!)
        set_seeds(seed)
        m_full = build_hybrid_model(window, n_feat, hp)
        m_full.fit(
            X_full_s,
            t_full_s,
            epochs=best_ep,
            batch_size=batch_size,
            shuffle=False,
            verbose=0,
        )
        tp_s = m_full.predict(X_te_s, verbose=0).reshape(-1, 1)
        tp = y_scaler_full.inverse_transform(tp_s).ravel() + (b_te if delta else 0.0)
        test_preds.append(tp.astype(np.float64))
        print(f"  [Hybrid-{mode_label} seed={seed}] best_epoch={best_ep:3d} | val_2024_rmse={np.sqrt(mean_squared_error(y_va, vp)):.4f}", flush=True)

    return np.mean(val_preds, axis=0), np.mean(test_preds, axis=0), best_epochs, test_preds


def find_best_blend_weight(y_true: np.ndarray, p_xgb: np.ndarray, p_dl: np.ndarray) -> float:
    """Grid-search w in [0, 1] strictly on 2024 val minimizing RMSE for w*XGB + (1-w)*DL."""
    ws = np.linspace(0.0, 1.0, 101)
    rmses = [np.sqrt(mean_squared_error(y_true, w * p_xgb + (1.0 - w) * p_dl)) for w in ws]
    return float(ws[int(np.argmin(rmses))])


def main() -> None:
    meta = json.loads((ARTIFACTS_DIR / STATION / "meta.json").read_text(encoding="utf-8"))
    v1_feats: list[str] = meta["feature_cols"]
    window = int(meta["window_size"])
    hp = dict(meta["best_hyperparameters"])
    # Slightly gentle regularization on the raw/delta neural runs matching saved v1 config.
    print(f"Architecture hp (from meta.json, no 2025 early stopping): {hp}\n", flush=True)

    df = pd.read_csv(DATA_DIR / f"{STATION}_daily_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    stl_df = pd.read_csv(DATA_DIR / f"{STATION}_stl_{meta.get('stl_mode', 'fast')}_cache.csv")[
        ["trend", "seasonal", "resid"]
    ]
    df = pd.concat([df, stl_df], axis=1)
    for lag in range(1, MAX_LAG + 1):
        df[f"{TARGET_COL}_lag{lag}"] = df[TARGET_COL].shift(lag)
    df = df.dropna(subset=v1_feats + [TARGET_COL]).reset_index(drop=True)

    X_3d, y_all, base_all, dates = make_3d_windows(
        df[v1_feats].to_numpy(dtype=np.float64),
        df[TARGET_COL].to_numpy(dtype=np.float64),
        df["date"],
        window=window,
    )
    X_flat = X_3d.reshape(len(X_3d), -1)

    tr_mask = (dates.dt.year < VAL_YEAR).to_numpy()
    va_mask = (dates.dt.year == VAL_YEAR).to_numpy()
    full_mask = (dates.dt.year <= TRAIN_END_YEAR).to_numpy()
    te_mask = (dates.dt.year == TEST_YEAR).to_numpy()

    y_va, b_va = y_all[va_mask], base_all[va_mask]
    y_te, b_te = y_all[te_mask], base_all[te_mask]
    test_dates = dates[te_mask].reset_index(drop=True)
    measured_mask = load_measured_test_mask(STATION, test_dates, year=TEST_YEAR)

    print(
        f"Splits: train_2021_2023={int(tr_mask.sum())}, val_2024={int(va_mask.sum())}, "
        f"full_train_2021_2024={int(full_mask.sum())}, test_2025={int(te_mask.sum())} "
        f"(measured_only={int(measured_mask.sum()) if measured_mask is not None else 0})\n",
        flush=True,
    )

    xgb_raw_params = {
        "learning_rate": 0.03,
        "max_depth": 4,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 2.0,
    }
    xgb_delta_params = {
        "learning_rate": 0.02,
        "max_depth": 3,
        "min_child_weight": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.5,
        "reg_lambda": 5.0,
    }

    print("Running XGBoost (raw & delta)...", flush=True)
    va_xgb_raw, te_xgb_raw, n_raw = fit_eval_xgb(
        X_flat[tr_mask], y_all[tr_mask], base_all[tr_mask],
        X_flat[va_mask], y_va, b_va,
        X_flat[full_mask], y_all[full_mask], base_all[full_mask],
        X_flat[te_mask], b_te,
        xgb_raw_params, delta=False,
    )
    va_xgb_del, te_xgb_del, n_del = fit_eval_xgb(
        X_flat[tr_mask], y_all[tr_mask], base_all[tr_mask],
        X_flat[va_mask], y_va, b_va,
        X_flat[full_mask], y_all[full_mask], base_all[full_mask],
        X_flat[te_mask], b_te,
        xgb_delta_params, delta=True,
    )

    print("Running STL-CNN-BiLSTM-AM (raw, 3 seeds)...", flush=True)
    va_dl_raw, te_dl_raw, eps_raw, _ = fit_eval_hybrid(
        X_3d[tr_mask], y_all[tr_mask], base_all[tr_mask],
        X_3d[va_mask], y_va, b_va,
        X_3d[full_mask], y_all[full_mask], base_all[full_mask],
        X_3d[te_mask], b_te,
        hp, delta=False,
    )

    print("Running STL-CNN-BiLSTM-AM (delta, 3 seeds)...", flush=True)
    va_dl_del, te_dl_del, eps_del, te_dl_del_seeds = fit_eval_hybrid(
        X_3d[tr_mask], y_all[tr_mask], base_all[tr_mask],
        X_3d[va_mask], y_va, b_va,
        X_3d[full_mask], y_all[full_mask], base_all[full_mask],
        X_3d[te_mask], b_te,
        hp, delta=True,
    )

    # Blends (delta models)
    te_blend_50 = 0.5 * te_xgb_del + 0.5 * te_dl_del
    w_val = find_best_blend_weight(y_va, va_xgb_del, va_dl_del)
    te_blend_opt = w_val * te_xgb_del + (1.0 - w_val) * te_dl_del

    rows = []

    def add(name: str, va_pred: np.ndarray | None, te_pred: np.ndarray, note: str = "") -> None:
        v_rmse = round(float(np.sqrt(mean_squared_error(y_va, va_pred))), 4) if va_pred is not None else None
        m_all = compute_metrics(y_te, te_pred)
        m_meas = compute_metrics(y_te[measured_mask], te_pred[measured_mask]) if measured_mask is not None else {"rmse": None, "mae": None, "r2": None}
        rows.append(
            {
                "model": name,
                "val_2024_rmse": v_rmse,
                "test_all_rmse": m_all["rmse"],
                "test_all_mae": m_all["mae"],
                "test_all_r2": m_all["r2"],
                "test_meas_rmse": m_meas["rmse"],
                "test_meas_r2": m_meas["r2"],
                "note": note,
            }
        )

    add("Naive Persistence (y[t-1])", b_va, b_te, "baseline")
    add("XGBoost (raw, 7x16)", va_xgb_raw, te_xgb_raw, f"n_trees={n_raw}")
    add("STL-CNN-BiLSTM-AM (raw, 3-seed avg)", va_dl_raw, te_dl_raw, f"epochs={eps_raw}")
    add("XGBoost (delta, 7x16)", va_xgb_del, te_xgb_del, f"n_trees={n_del}")
    add("STL-CNN-BiLSTM-AM (delta, 3-seed avg)", va_dl_del, te_dl_del, f"epochs={eps_del}")
    for s, tp in zip(SEEDS, te_dl_del_seeds):
        add(f"  └─ Hybrid delta (seed={s})", None, tp, "single seed")
    add("Blend 50/50 (XGB-d + Hybrid-d)", 0.5 * va_xgb_del + 0.5 * va_dl_del, te_blend_50, "fixed 0.5/0.5")
    add(
        f"Blend Val-Tuned ({w_val:.2f} XGB-d / {1-w_val:.2f} Hyb-d)",
        w_val * va_xgb_del + (1.0 - w_val) * va_dl_del,
        te_blend_opt,
        "w fit on 2024 only",
    )

    # Reference row: previously saved v1 (early-stopped on 2025)
    m_v1 = meta["metrics"]
    m_v1_m = meta["metrics_measured_only"]
    rows.append(
        {
            "model": "[ref] Saved v1 Hybrid (raw, 2025-ES)",
            "val_2024_rmse": None,
            "test_all_rmse": m_v1["rmse_ug_m3"],
            "test_all_mae": m_v1["mae_ug_m3"],
            "test_all_r2": m_v1["r2"],
            "test_meas_rmse": m_v1_m["rmse_ug_m3"],
            "test_meas_r2": m_v1_m["r2"],
            "note": "early-stopped on 2025",
        }
    )

    summary = pd.DataFrame(rows)
    print("\n=== FAIR 2x2 HOLDOUT SHOWDOWN (WORLI: 2021-2023 train | 2024 val | 2025 untouched test) ===")
    print(summary.to_string(index=False))

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = PLOTS_DIR / "fair_2x2_showdown.csv"
    summary.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
