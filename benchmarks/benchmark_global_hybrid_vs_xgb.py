"""Global PM2.5 multi-horizon showdown: XGBoost (delta) vs. STL-CNN-BiLSTM-AM (delta).

Evaluates whether 10.2x more data (195,078 daily rows across 122 global zones from
`backend/data/global_daily_openmeteo.csv`) closes the accuracy gap between the paper's
hybrid architecture (Sreenivasulu & Rayalu, 2024) and Global XGBoost across horizons t+1..t+7.

Strict zero-leakage protocol (matches `backend/models_global/meta.json` boundaries):
  - Global splits by target_date:
      * train      : target_date < 2025-12-26
      * val        : 2025-12-26 .. 2026-06-23 (180 days; early stopping & blend weight ONLY)
      * full_train : target_date < 2026-06-24 (train + val refit)
      * test       : target_date >= 2026-06-24 (180 untouched days = 21,960 samples/horizon)
  - Causal per-zone STL decomposition (`period=365`, fit strictly before split boundary).
  - Contiguous per-zone 7-day windowing (never crosses zone boundaries).
  - Feature parity ablation:
      1) Naive Persistence
      2) Global XGBoost (delta)         — same feature contract & params as production
      3) STL-CNN-BiLSTM-AM (Past-Only)  — 7-day past window + causal STL only
      4) STL-CNN-BiLSTM-AM (Weather-Fused) — past sequence + equal future-weather/lat/lon context
      5) Val-Tuned Blend (XGB + Weather-Fused Hybrid)
  - Optional 3-seed stability check at t+1 (seeds 42, 7, 123).

Usage:
    python benchmarks/benchmark_global_hybrid_vs_xgb.py
    python benchmarks/benchmark_global_hybrid_vs_xgb.py --quick   # Fast smoke test (reduced zones/epochs)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers, regularizers
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import STL
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = REPO_ROOT / "backend" / "data" / "global_daily_openmeteo.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "plots" / "global_showdown"

POLLUTANTS = ("pm2_5", "pm10", "no2", "so2", "o3")
HORIZONS = (1, 2, 3, 4, 5, 6, 7)
INDIA_12_ZONES = frozenset(
    {
        "ahmedabad",
        "bengaluru",
        "bkc",
        "borivali",
        "chennai",
        "colaba",
        "delhi",
        "hyderabad",
        "kolkata",
        "powai",
        "pune",
        "worli",
    }
)

XGB_GLOBAL_PARAMS = {
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 25,
    "subsample": 0.8,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.5,
    "reg_lambda": 5.0,
    "tree_method": "hist",
}


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


@keras.utils.register_keras_serializable(package="miasma_global", name="AttentionLayer")
class AttentionLayer(layers.Layer):
    """Additive temporal attention layer over BiLSTM sequence steps."""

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


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def add_causal_zone_stl(df: pd.DataFrame, cutoff_date: pd.Timestamp, period: int = 365) -> pd.DataFrame:
    """Compute strictly causal per-zone STL decomposition before `cutoff_date`."""
    out_frames: list[pd.DataFrame] = []
    for _, g in df.groupby("zone", sort=True):
        g = g.sort_values("date").reset_index(drop=True).copy()
        values = g["pm2_5"].to_numpy(dtype=np.float64)
        train_mask = g["date"] < cutoff_date
        train_n = int(train_mask.sum())

        if train_n < 2 * period:
            # Fallback if a shorter custom zone is tested
            trend = pd.Series(values).rolling(30, min_periods=1).mean().to_numpy()
            seasonal = np.zeros_like(values)
            resid = values - trend
        else:
            fit_res = STL(values[:train_n], period=period, robust=True).fit()
            trend = np.empty(len(values), dtype=np.float64)
            seasonal = np.empty(len(values), dtype=np.float64)
            resid = np.empty(len(values), dtype=np.float64)
            trend[:train_n] = fit_res.trend
            seasonal[:train_n] = fit_res.seasonal
            resid[:train_n] = fit_res.resid

            seasonal_cycle = fit_res.seasonal[-period:]
            last_trend = float(fit_res.trend[-1])
            for offset in range(len(values) - train_n):
                idx = train_n + offset
                s_val = float(seasonal_cycle[offset % period])
                trend[idx] = last_trend
                seasonal[idx] = s_val
                resid[idx] = float(values[idx]) - last_trend - s_val

        g["stl_trend"] = trend
        g["stl_seasonal"] = seasonal
        g["stl_resid"] = resid
        out_frames.append(g)

    return pd.concat(out_frames, ignore_index=True)


def build_xgb_table(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Build exact feature table matching `backend/services/features.py` for PM2.5."""
    frames: list[pd.DataFrame] = []
    other_pollutants = [p for p in POLLUTANTS if p != "pm2_5"]
    for _, g in df.groupby("zone", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        out = pd.DataFrame(
            {
                "date": g["date"],
                "target_date": g["date"].shift(-horizon),
                "zone": g["zone"],
                "lat": g["lat"].astype(float),
                "lon": g["lon"].astype(float),
                "base": g["pm2_5"].astype(float),
                "y_true": g["pm2_5"].shift(-horizon).astype(float),
            }
        )
        out["delta"] = out["y_true"] - out["base"]
        target_series = g["pm2_5"].astype(float)
        for lag in range(7):
            out[f"pm2_5_lag{lag}"] = target_series.shift(lag)
        out["pm2_5_roll_mean_3"] = target_series.rolling(3, min_periods=2).mean()
        out["pm2_5_roll_std_3"] = target_series.rolling(3, min_periods=2).std().fillna(0.0)
        out["pm2_5_roll_mean_7"] = target_series.rolling(7, min_periods=3).mean()
        out["pm2_5_roll_std_7"] = target_series.rolling(7, min_periods=3).std().fillna(0.0)
        out["pm2_5_diff_0_1"] = out["pm2_5_lag0"] - out["pm2_5_lag1"]

        for other in other_pollutants:
            out[f"{other}_lag0"] = g[other].astype(float)

        wd0_rad = np.deg2rad(g["wd"].astype(float) % 360.0)
        out["at_0"] = g["at"].astype(float)
        out["rh_0"] = g["rh"].astype(float)
        out["ws_0"] = g["ws"].astype(float)
        out["wd_sin_0"] = np.sin(wd0_rad)
        out["wd_cos_0"] = np.cos(wd0_rad)
        out["bp_0"] = g["bp"].astype(float)

        at_fut = g["at"].shift(-horizon).astype(float)
        rh_fut = g["rh"].shift(-horizon).astype(float)
        ws_fut = g["ws"].shift(-horizon).astype(float)
        wd_fut_rad = np.deg2rad(g["wd"].shift(-horizon).astype(float) % 360.0)
        bp_fut = g["bp"].shift(-horizon).astype(float)

        out["at_fut"] = at_fut
        out["rh_fut"] = rh_fut
        out["ws_fut"] = ws_fut
        out["wd_sin_fut"] = np.sin(wd_fut_rad)
        out["wd_cos_fut"] = np.cos(wd_fut_rad)
        out["bp_fut"] = bp_fut
        out["at_delta"] = at_fut - out["at_0"]
        out["rh_delta"] = rh_fut - out["rh_0"]
        out["ws_delta"] = ws_fut - out["ws_0"]
        out["bp_delta"] = bp_fut - out["bp_0"]

        t_dates = pd.to_datetime(out["target_date"])
        doy = t_dates.dt.dayofyear.astype(float)
        dow = t_dates.dt.dayofweek.astype(float)
        out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
        out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
        out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        out["month"] = t_dates.dt.month.astype(float)
        frames.append(out)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["target_date", "base", "y_true", "delta", "pm2_5_lag0"])
    return combined.sort_values(["date", "zone"]).reset_index(drop=True)


def run_global_xgb_pm25(
    df_raw: pd.DataFrame,
    val_start: pd.Timestamp,
    test_start: pd.Timestamp,
    xgb_device: str = "cpu",
) -> dict[int, dict]:
    """Train & evaluate Global XGBoost (delta) across PM2.5 horizons 1..7."""
    exclude = {"date", "target_date", "zone", "base", "y_true", "delta"}
    results: dict[int, dict] = {}
    params = dict(XGB_GLOBAL_PARAMS, device=xgb_device)

    for h in HORIZONS:
        t0 = time.perf_counter()
        tbl = build_xgb_table(df_raw, h)
        feat_cols = [c for c in tbl.columns if c not in exclude]

        tr = tbl[tbl["target_date"] < val_start]
        va = tbl[(tbl["target_date"] >= val_start) & (tbl["target_date"] < test_start)]
        full = tbl[tbl["target_date"] < test_start]
        te = tbl[tbl["target_date"] >= test_start].copy()

        es = XGBRegressor(
            n_estimators=1500,
            early_stopping_rounds=50,
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1,
            **params,
        )
        es.fit(
            tr[feat_cols].to_numpy(np.float32),
            tr["delta"].to_numpy(np.float32),
            eval_set=[(va[feat_cols].to_numpy(np.float32), va["delta"].to_numpy(np.float32))],
            verbose=False,
        )
        best_n = max(20, int(es.best_iteration) + 1)
        va_pred = np.maximum(0.0, va["base"].to_numpy(np.float64) + es.predict(va[feat_cols].to_numpy(np.float32)))

        final = XGBRegressor(n_estimators=best_n, random_state=42, n_jobs=-1, **params)
        final.fit(full[feat_cols].to_numpy(np.float32), full["delta"].to_numpy(np.float32), verbose=False)
        te_pred = np.maximum(0.0, te["base"].to_numpy(np.float64) + final.predict(te[feat_cols].to_numpy(np.float32)))

        va_df = pd.DataFrame(
            {
                "zone": va["zone"].to_numpy(),
                "target_date": pd.to_datetime(va["target_date"]).dt.normalize(),
                "y_true": va["y_true"].to_numpy(np.float64),
                "base": va["base"].to_numpy(np.float64),
                "pred_xgb": va_pred,
            }
        )
        te_df = pd.DataFrame(
            {
                "zone": te["zone"].to_numpy(),
                "target_date": pd.to_datetime(te["target_date"]).dt.normalize(),
                "y_true": te["y_true"].to_numpy(np.float64),
                "base": te["base"].to_numpy(np.float64),
                "pred_xgb": te_pred,
            }
        )
        m_all = metrics_dict(te_df["y_true"].to_numpy(), te_pred)
        m_naive = metrics_dict(te_df["y_true"].to_numpy(), te_df["base"].to_numpy())
        in_mask = te_df["zone"].isin(INDIA_12_ZONES).to_numpy()
        m_in = metrics_dict(te_df["y_true"].to_numpy()[in_mask], te_pred[in_mask]) if in_mask.any() else None

        elapsed = time.perf_counter() - t0
        print(
            f"  [XGB-Global] PM2.5 t+{h} | trees={best_n:4d} | RMSE={m_all['rmse']:.4f} "
            f"(R2={m_all['r2']:.4f}) vs Naive={m_naive['rmse']:.4f} | "
            f"India-12 RMSE={m_in['rmse'] if m_in else 'N/A'} | {elapsed:.1f}s",
            flush=True,
        )
        results[h] = {
            "best_trees": best_n,
            "val_df": va_df,
            "test_df": te_df,
            "global": m_all,
            "naive": m_naive,
            "india12": m_in,
        }
    return results


def build_dl_tensors(
    df_with_stl: pd.DataFrame,
    val_start: pd.Timestamp,
    test_start: pd.Timestamp,
    window: int = 7,
) -> dict:
    """Slice strictly intra-zone `(N, 7, F_seq)` windows & `(N, 7, F_ctx)` future weather context."""
    seq_list, ctx_list = [], []
    base_list, ytrue_list, delta_list = [], [], []
    origin_dates_list, target_dates_list, zones_list = [], [], []
    train_w_list, val_w_list, full_w_list, test_w_list = [], [], [], []

    for zone, g in df_with_stl.groupby("zone", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates_np = g["date"].to_numpy()
        pm = g["pm2_5"].to_numpy(np.float64)
        wd_rad = np.deg2rad(g["wd"].to_numpy(np.float64) % 360.0)
        doy = g["date"].dt.dayofyear.to_numpy(np.float64)
        dow = g["date"].dt.dayofweek.to_numpy(np.float64)

        seq_feats = np.column_stack(
            [
                pm,
                g["pm10"].to_numpy(np.float64),
                g["no2"].to_numpy(np.float64),
                g["so2"].to_numpy(np.float64),
                g["o3"].to_numpy(np.float64),
                g["stl_trend"].to_numpy(np.float64),
                g["stl_seasonal"].to_numpy(np.float64),
                g["stl_resid"].to_numpy(np.float64),
                g["at"].to_numpy(np.float64),
                g["rh"].to_numpy(np.float64),
                g["ws"].to_numpy(np.float64),
                np.sin(wd_rad),
                np.cos(wd_rad),
                g["bp"].to_numpy(np.float64),
                np.sin(2.0 * np.pi * doy / 365.25),
                np.cos(2.0 * np.pi * doy / 365.25),
                g["date"].dt.month.to_numpy(np.float64),
            ]
        )  # (n, 17)

        at_arr = g["at"].to_numpy(np.float64)
        rh_arr = g["rh"].to_numpy(np.float64)
        ws_arr = g["ws"].to_numpy(np.float64)
        bp_arr = g["bp"].to_numpy(np.float64)
        wd_s_arr = np.sin(wd_rad)
        wd_c_arr = np.cos(wd_rad)
        doy_s_arr = np.sin(2.0 * np.pi * doy / 365.25)
        doy_c_arr = np.cos(2.0 * np.pi * doy / 365.25)
        dow_s_arr = np.sin(2.0 * np.pi * dow / 7.0)
        dow_c_arr = np.cos(2.0 * np.pi * dow / 7.0)
        month_arr = g["date"].dt.month.to_numpy(np.float64)
        lat_val = float(g["lat"].iloc[0])
        lon_val = float(g["lon"].iloc[0])

        # Sliding past sequence windows ending at origin t in [window-1 .. n-2]
        m = n - window
        sw = np.lib.stride_tricks.sliding_window_view(seq_feats[: n - 1], window_shape=window, axis=0)
        # sliding_window_view shape: (m, F_seq, window) -> transpose to (m, window, F_seq)
        z_seq = np.transpose(sw, (0, 2, 1))
        origins = np.arange(window - 1, n - 1)  # len == m

        z_ctx = np.zeros((m, 7, 17), dtype=np.float64)
        z_base = pm[origins]
        z_ytrue = np.zeros((m, 7), dtype=np.float64)
        z_delta = np.zeros((m, 7), dtype=np.float64)
        z_tdates = np.empty((m, 7), dtype="datetime64[ns]")
        z_train_w = np.zeros((m, 7), dtype=np.float32)
        z_val_w = np.zeros((m, 7), dtype=np.float32)
        z_full_w = np.zeros((m, 7), dtype=np.float32)
        z_test_w = np.zeros((m, 7), dtype=np.float32)

        val_ns = np.datetime64(val_start)
        test_ns = np.datetime64(test_start)

        for k, h in enumerate(HORIZONS):
            t_idx = origins + h
            valid = t_idx < n
            safe_idx = np.minimum(t_idx, n - 1)

            z_tdates[:, k] = dates_np[safe_idx]
            z_ytrue[:, k] = np.where(valid, pm[safe_idx], 0.0)
            z_delta[:, k] = np.where(valid, pm[safe_idx] - z_base, 0.0)

            ctx_k = np.column_stack(
                [
                    at_arr[safe_idx],
                    rh_arr[safe_idx],
                    ws_arr[safe_idx],
                    wd_s_arr[safe_idx],
                    wd_c_arr[safe_idx],
                    bp_arr[safe_idx],
                    at_arr[safe_idx] - at_arr[origins],
                    rh_arr[safe_idx] - rh_arr[origins],
                    ws_arr[safe_idx] - ws_arr[origins],
                    bp_arr[safe_idx] - bp_arr[origins],
                    doy_s_arr[safe_idx],
                    doy_c_arr[safe_idx],
                    dow_s_arr[safe_idx],
                    dow_c_arr[safe_idx],
                    month_arr[safe_idx],
                    np.full(m, lat_val),
                    np.full(m, lon_val),
                ]
            )
            z_ctx[:, k, :] = np.where(valid[:, None], ctx_k, 0.0)

            td = dates_np[safe_idx]
            z_train_w[:, k] = (valid & (td < val_ns)).astype(np.float32)
            z_val_w[:, k] = (valid & (td >= val_ns) & (td < test_ns)).astype(np.float32)
            z_full_w[:, k] = (valid & (td < test_ns)).astype(np.float32)
            z_test_w[:, k] = (valid & (td >= test_ns)).astype(np.float32)

        seq_list.append(z_seq)
        ctx_list.append(z_ctx)
        base_list.append(z_base)
        ytrue_list.append(z_ytrue)
        delta_list.append(z_delta)
        origin_dates_list.append(dates_np[origins])
        target_dates_list.append(z_tdates)
        zones_list.append(np.full(m, zone, dtype=object))
        train_w_list.append(z_train_w)
        val_w_list.append(z_val_w)
        full_w_list.append(z_full_w)
        test_w_list.append(z_test_w)

    return {
        "X_seq": np.concatenate(seq_list, axis=0),
        "X_ctx": np.concatenate(ctx_list, axis=0),
        "base": np.concatenate(base_list, axis=0),
        "y_true": np.concatenate(ytrue_list, axis=0),
        "delta": np.concatenate(delta_list, axis=0),
        "origin_dates": np.concatenate(origin_dates_list, axis=0),
        "target_dates": np.concatenate(target_dates_list, axis=0),
        "zones": np.concatenate(zones_list, axis=0),
        "train_w": np.concatenate(train_w_list, axis=0),
        "val_w": np.concatenate(val_w_list, axis=0),
        "full_w": np.concatenate(full_w_list, axis=0),
        "test_w": np.concatenate(test_w_list, axis=0),
    }


def scale_tensors(
    X_seq: np.ndarray,
    X_ctx: np.ndarray,
    delta: np.ndarray,
    fit_row_mask: np.ndarray,
    fit_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scale 3D sequence, 3D context, and per-horizon delta targets strictly on training data."""
    n, w, f_seq = X_seq.shape
    _, h_dim, f_ctx = X_ctx.shape

    seq_scaler = StandardScaler()
    seq_scaler.fit(X_seq[fit_row_mask].reshape(-1, f_seq))
    X_seq_s = seq_scaler.transform(X_seq.reshape(-1, f_seq)).reshape(n, w, f_seq).astype(np.float32)

    ctx_scaler = StandardScaler()
    ctx_scaler.fit(X_ctx[fit_w > 0.5])
    X_ctx_s = ctx_scaler.transform(X_ctx.reshape(-1, f_ctx)).reshape(n, h_dim, f_ctx).astype(np.float32)

    # Per-horizon z-scoring keeps t+1..t+7 MSE loss balanced despite growing variance with horizon.
    mu = np.zeros(h_dim, dtype=np.float64)
    sigma = np.ones(h_dim, dtype=np.float64)
    for k in range(h_dim):
        vals = delta[fit_w[:, k] > 0.5, k]
        mu[k] = float(np.mean(vals))
        sigma[k] = max(float(np.std(vals)), 1e-6)
    delta_s = ((delta - mu[None, :]) / sigma[None, :]).astype(np.float32)

    return X_seq_s, X_ctx_s, delta_s, mu, sigma


def build_hybrid_multihorizon(
    window: int,
    f_seq: int,
    f_ctx: int | None,
    weather_fused: bool,
    conv_filters: int = 64,
    bilstm_units: int = 64,
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
    n_horizons: int = 7,
) -> keras.Model:
    """Build STL-CNN-BiLSTM-AM with optional future-weather context fusion."""
    seq_in = keras.Input(shape=(window, f_seq), name="past_sequence")
    mask_in = keras.Input(shape=(n_horizons,), name="target_mask")

    x = layers.Conv1D(
        filters=conv_filters,
        kernel_size=3,
        padding="same",
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="conv1d",
    )(seq_in)
    # Keep standard activations + recurrent_dropout=0 so Colab T4 uses cuDNN BiLSTM kernels
    x = layers.Bidirectional(
        layers.LSTM(units=bilstm_units, return_sequences=True),
        name="bilstm",
    )(x)
    x = layers.Dropout(rate=dropout_rate, name="dropout")(x)
    past_ctx = AttentionLayer(name="attention")(x)  # (batch, 2 * bilstm_units)

    inputs = [seq_in]
    if weather_fused and f_ctx is not None:
        ctx_in = keras.Input(shape=(n_horizons, f_ctx), name="future_weather_ctx")
        inputs.append(ctx_in)
        rep = layers.RepeatVector(n_horizons, name="broadcast_past")(past_ctx)
        merged = layers.Concatenate(axis=-1, name="fuse_past_and_weather")([rep, ctx_in])
        h_repr = layers.TimeDistributed(
            layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
            name="fusion_mlp",
        )(merged)
        h_repr = layers.Dropout(rate=dropout_rate, name="fusion_dropout")(h_repr)
        raw_pred = layers.TimeDistributed(layers.Dense(1), name="delta_head")(h_repr)
        raw_pred = layers.Reshape((n_horizons,), name="raw_deltas")(raw_pred)
    else:
        h_repr = layers.Dense(64, activation="relu", name="past_head_hidden")(past_ctx)
        raw_pred = layers.Dense(n_horizons, name="raw_deltas")(h_repr)

    masked_pred = layers.Multiply(name="masked_deltas")([raw_pred, mask_in])
    inputs.append(mask_in)

    model = keras.Model(
        inputs=inputs,
        outputs=masked_pred,
        name=f"stl_cnn_bilstm_am_{'fused' if weather_fused else 'past'}",
    )
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss="mse")
    return model


def fit_eval_hybrid_variant(
    tensors_s1: dict,
    tensors_s2: dict,
    weather_fused: bool,
    val_start: pd.Timestamp,
    test_start: pd.Timestamp,
    seed: int = 42,
    max_epochs: int = 45,
    batch_size: int = 256,
    patience: int = 8,
) -> dict:
    """Two-stage strict holdout training: Stage 1 (train->val ES) then Stage 2 (full->test)."""
    t0 = time.perf_counter()
    tag = "Weather-Fused" if weather_fused else "Past-Only"

    # Stage 1 scaling & masks
    s1_fit_rows = tensors_s1["origin_dates"] < np.datetime64(val_start)
    X_seq1, X_ctx1, d_s1, mu1, sig1 = scale_tensors(
        tensors_s1["X_seq"], tensors_s1["X_ctx"], tensors_s1["delta"], s1_fit_rows, tensors_s1["train_w"]
    )
    tr_idx = np.where(tensors_s1["train_w"].sum(axis=1) > 0)[0]
    va_idx = np.where(tensors_s1["val_w"].sum(axis=1) > 0)[0]

    def pack_inputs(X_seq, X_ctx, w_mat, idx=None):
        xs = [X_seq[idx] if idx is not None else X_seq]
        if weather_fused:
            xs.append(X_ctx[idx] if idx is not None else X_ctx)
        xs.append(w_mat[idx] if idx is not None else w_mat)
        return xs

    set_seeds(seed)
    m1 = build_hybrid_multihorizon(
        window=X_seq1.shape[1],
        f_seq=X_seq1.shape[2],
        f_ctx=X_ctx1.shape[2],
        weather_fused=weather_fused,
    )
    cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    hist = m1.fit(
        pack_inputs(X_seq1, X_ctx1, tensors_s1["train_w"], tr_idx),
        d_s1[tr_idx] * tensors_s1["train_w"][tr_idx],
        validation_data=(
            pack_inputs(X_seq1, X_ctx1, tensors_s1["val_w"], va_idx),
            d_s1[va_idx] * tensors_s1["val_w"][va_idx],
        ),
        epochs=max_epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=[cb],
        verbose=0,
    )
    best_ep = max(2, int(np.argmin(hist.history["val_loss"])) + 1)

    ones_va = np.ones((len(va_idx), 7), dtype=np.float32)
    va_pred_s = m1.predict(pack_inputs(X_seq1, X_ctx1, ones_va, va_idx), batch_size=512, verbose=0)
    va_delta_pred = va_pred_s * sig1[None, :] + mu1[None, :]
    va_pm_pred = np.maximum(0.0, tensors_s1["base"][va_idx, None] + va_delta_pred)

    # Stage 2 refit strictly < test_start
    s2_fit_rows = tensors_s2["origin_dates"] < np.datetime64(test_start)
    X_seq2, X_ctx2, d_s2, mu2, sig2 = scale_tensors(
        tensors_s2["X_seq"], tensors_s2["X_ctx"], tensors_s2["delta"], s2_fit_rows, tensors_s2["full_w"]
    )
    full_idx = np.where(tensors_s2["full_w"].sum(axis=1) > 0)[0]
    te_idx = np.where(tensors_s2["test_w"].sum(axis=1) > 0)[0]

    set_seeds(seed)
    m2 = build_hybrid_multihorizon(
        window=X_seq2.shape[1],
        f_seq=X_seq2.shape[2],
        f_ctx=X_ctx2.shape[2],
        weather_fused=weather_fused,
    )
    m2.fit(
        pack_inputs(X_seq2, X_ctx2, tensors_s2["full_w"], full_idx),
        d_s2[full_idx] * tensors_s2["full_w"][full_idx],
        epochs=best_ep,
        batch_size=batch_size,
        shuffle=True,
        verbose=0,
    )
    ones_te = np.ones((len(te_idx), 7), dtype=np.float32)
    te_pred_s = m2.predict(pack_inputs(X_seq2, X_ctx2, ones_te, te_idx), batch_size=512, verbose=0)
    te_delta_pred = te_pred_s * sig2[None, :] + mu2[None, :]
    te_pm_pred = np.maximum(0.0, tensors_s2["base"][te_idx, None] + te_delta_pred)

    print(
        f"  [Hybrid-{tag} seed={seed}] best_ep={best_ep:2d}/{max_epochs} | finished in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        "best_epoch": best_ep,
        "val_history": [float(v) for v in hist.history["val_loss"]],
        "va_idx": va_idx,
        "va_pm_pred": va_pm_pred,
        "te_idx": te_idx,
        "te_pm_pred": te_pm_pred,
    }


def extract_horizon_table(tensors: dict, subset_idx: np.ndarray, pm_pred: np.ndarray, w_key: str, h_idx: int) -> pd.DataFrame:
    """Align `(zone, target_date)` predictions identically to XGBoost horizon DataFrame."""
    mask = tensors[w_key][subset_idx, h_idx] > 0.5
    rows_i = subset_idx[mask]
    return pd.DataFrame(
        {
            "zone": tensors["zones"][rows_i],
            "target_date": pd.to_datetime(tensors["target_dates"][rows_i, h_idx]).normalize(),
            "y_true": tensors["y_true"][rows_i, h_idx],
            "base": tensors["base"][rows_i],
            "pred": pm_pred[mask, h_idx],
        }
    )


def fit_eval_hybrid_seeds(
    tensors_s1: dict,
    tensors_s2: dict,
    weather_fused: bool,
    val_start: pd.Timestamp,
    test_start: pd.Timestamp,
    seeds: tuple[int, ...] = (42,),
    max_epochs: int = 45,
    batch_size: int = 256,
) -> dict:
    """Run 1 or more random seeds for a hybrid variant and average their predictions."""
    runs = [
        fit_eval_hybrid_variant(
            tensors_s1,
            tensors_s2,
            weather_fused=weather_fused,
            val_start=val_start,
            test_start=test_start,
            seed=s,
            max_epochs=max_epochs,
            batch_size=batch_size,
        )
        for s in seeds
    ]
    return {
        "seeds": list(seeds),
        "best_epochs": [r["best_epoch"] for r in runs],
        "va_idx": runs[0]["va_idx"],
        "va_pm_pred": np.mean([r["va_pm_pred"] for r in runs], axis=0),
        "te_idx": runs[0]["te_idx"],
        "te_pm_pred": np.mean([r["te_pm_pred"] for r in runs], axis=0),
        "per_seed_te_pm_pred": [r["te_pm_pred"] for r in runs],
    }


def save_plots(summary_df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for scope, ax in [("global", axes[0]), ("india12", axes[1])]:
        sub = summary_df[summary_df["scope"] == scope]
        for model_name, style in [
            ("Naive Persistence", {"color": "#64748b", "ls": "--", "marker": "o"}),
            ("XGBoost (delta)", {"color": "#051F20", "ls": "-", "marker": "s", "lw": 2.4}),
            ("Hybrid (Past-Only)", {"color": "#d97706", "ls": "-.", "marker": "^", "lw": 2.0}),
            ("Hybrid (Weather-Fused)", {"color": "#105243", "ls": "-", "marker": "D", "lw": 2.2}),
            ("Blend (XGB + Weather-Fused)", {"color": "#4f46e5", "ls": ":", "marker": "*", "lw": 2.2}),
        ]:
            m_df = sub[sub["model"] == model_name].sort_values("horizon")
            if not m_df.empty:
                ax.plot(m_df["horizon"], m_df["rmse"], label=model_name, **style)
        ax.set_title("Global (122 Zones)" if scope == "global" else "India-12 Reference Subset")
        ax.set_xlabel("Forecast Horizon (Days Ahead)")
        ax.set_ylabel("Test RMSE (µg/m³ PM2.5)")
        ax.set_xticks(HORIZONS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("10.2x Global Showdown: XGBoost vs. STL-CNN-BiLSTM-AM (Untouched Holdout)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "global_hybrid_vs_xgb_horizons.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Global PM2.5 Showdown: XGBoost vs. STL-CNN-BiLSTM-AM.")
    parser.add_argument("--data-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    parser.add_argument("--xgb-device", type=str, default="cpu")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test (18 zones, 6 epochs, 1 seed)")
    args = parser.parse_args()

    df_raw = pd.read_csv(args.data_csv)
    df_raw["date"] = pd.to_datetime(df_raw["date"]).dt.normalize()
    df_raw = df_raw.sort_values(["zone", "date"]).reset_index(drop=True)

    if args.quick:
        keep_zones = sorted(INDIA_12_ZONES) + sorted(set(df_raw["zone"]) - INDIA_12_ZONES)[:6]
        df_raw = df_raw[df_raw["zone"].isin(keep_zones)].reset_index(drop=True)
        args.epochs = 6
        args.seeds = [42]

    seeds = tuple(args.seeds)
    max_date = df_raw["date"].max()
    test_start = max_date - pd.Timedelta(days=179)
    val_start = test_start - pd.Timedelta(days=180)
    print(
        f"Dataset: {len(df_raw):,} rows | {df_raw['zone'].nunique()} zones | "
        f"{df_raw['date'].min().date()} .. {max_date.date()}\n"
        f"Splits : train < {val_start.date()} | val {val_start.date()}..{(test_start - pd.Timedelta(days=1)).date()} | test >= {test_start.date()}\n"
        f"GPUs   : {tf.config.list_physical_devices('GPU')} | seeds={seeds}\n",
        flush=True,
    )

    print("1/5 Running Global XGBoost (delta) t+1..t+7...", flush=True)
    xgb_res = run_global_xgb_pm25(df_raw, val_start, test_start, xgb_device=args.xgb_device)

    print("\n2/5 Computing leak-free causal STL per zone (Stage 1 & Stage 2)...", flush=True)
    t_stl = time.perf_counter()
    df_s1 = add_causal_zone_stl(df_raw, val_start)
    df_s2 = add_causal_zone_stl(df_raw, test_start)
    tensors_s1 = build_dl_tensors(df_s1, val_start, test_start)
    tensors_s2 = build_dl_tensors(df_s2, val_start, test_start)
    print(f"  Built tensors: X_seq={tensors_s2['X_seq'].shape}, X_ctx={tensors_s2['X_ctx'].shape} in {time.perf_counter()-t_stl:.1f}s", flush=True)

    print("\n3/5 Training Global STL-CNN-BiLSTM-AM (Past-Only, delta)...", flush=True)
    past_out = fit_eval_hybrid_seeds(
        tensors_s1, tensors_s2, weather_fused=False, val_start=val_start, test_start=test_start,
        seeds=(seeds[0],), max_epochs=args.epochs, batch_size=args.batch_size,
    )

    print(f"\n4/5 Training Global STL-CNN-BiLSTM-AM (Weather-Fused, delta, seeds={seeds})...", flush=True)
    fused_out = fit_eval_hybrid_seeds(
        tensors_s1, tensors_s2, weather_fused=True, val_start=val_start, test_start=test_start,
        seeds=seeds, max_epochs=args.epochs, batch_size=args.batch_size,
    )

    print("\n5/5 Aligning test sets & fitting Val-Tuned Blend...", flush=True)
    summary_rows: list[dict] = []
    seed_t1_metrics: list[dict] = []
    for seed_val, s_pred in zip(fused_out["seeds"], fused_out["per_seed_te_pm_pred"]):
        s_tbl = extract_horizon_table(tensors_s2, fused_out["te_idx"], s_pred, "test_w", 0)
        seed_t1_metrics.append({"seed": seed_val, **metrics_dict(s_tbl["y_true"].to_numpy(), s_tbl["pred"].to_numpy())})

    for h_idx, h in enumerate(HORIZONS):
        va_xgb = xgb_res[h]["val_df"]
        te_xgb = xgb_res[h]["test_df"]

        va_fused = extract_horizon_table(tensors_s1, fused_out["va_idx"], fused_out["va_pm_pred"], "val_w", h_idx)
        te_past = extract_horizon_table(tensors_s2, past_out["te_idx"], past_out["te_pm_pred"], "test_w", h_idx)
        te_fused = extract_horizon_table(tensors_s2, fused_out["te_idx"], fused_out["te_pm_pred"], "test_w", h_idx)

        va_merged = va_xgb.merge(va_fused[["zone", "target_date", "pred"]], on=["zone", "target_date"], how="inner")
        ws = np.linspace(0.0, 1.0, 101)
        val_rmses = [
            np.sqrt(mean_squared_error(va_merged["y_true"], w * va_merged["pred_xgb"] + (1.0 - w) * va_merged["pred"]))
            for w in ws
        ]
        best_w = float(ws[int(np.argmin(val_rmses))])

        te_merged = (
            te_xgb.merge(te_past[["zone", "target_date", "pred"]].rename(columns={"pred": "pred_past"}), on=["zone", "target_date"])
            .merge(te_fused[["zone", "target_date", "pred"]].rename(columns={"pred": "pred_fused"}), on=["zone", "target_date"])
        )
        te_merged["pred_blend"] = best_w * te_merged["pred_xgb"] + (1.0 - best_w) * te_merged["pred_fused"]

        for scope_name, mask in [
            ("global", np.ones(len(te_merged), dtype=bool)),
            ("india12", te_merged["zone"].isin(INDIA_12_ZONES).to_numpy()),
        ]:
            if not mask.any():
                continue
            y_t = te_merged["y_true"].to_numpy()[mask]
            for model_label, col_name, note in [
                ("Naive Persistence", "base", "baseline"),
                ("XGBoost (delta)", "pred_xgb", f"trees={xgb_res[h]['best_trees']}"),
                ("Hybrid (Past-Only)", "pred_past", f"ep={past_out['best_epochs']}"),
                ("Hybrid (Weather-Fused)", "pred_fused", f"ep={fused_out['best_epochs']}"),
                ("Blend (XGB + Weather-Fused)", "pred_blend", f"w_xgb={best_w:.2f}"),
            ]:
                m = metrics_dict(y_t, te_merged[col_name].to_numpy()[mask])
                summary_rows.append(
                    {
                        "scope": scope_name,
                        "horizon": h,
                        "model": model_label,
                        "samples": int(mask.sum()),
                        "rmse": m["rmse"],
                        "mae": m["mae"],
                        "r2": m["r2"],
                        "note": note,
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.out_dir / "global_hybrid_vs_xgb_summary.csv", index=False)
    (args.out_dir / "global_hybrid_vs_xgb_summary.json").write_text(
        json.dumps({"t1_seed_stability": seed_t1_metrics, "rows": summary_rows}, indent=2),
        encoding="utf-8",
    )
    save_plots(summary_df, args.out_dir)

    print("\n=== GLOBAL 122-ZONE PM2.5 SHOWDOWN (UNTOUCHED TEST >= 2026-06-24) ===")
    print(summary_df[summary_df["scope"] == "global"].to_string(index=False))
    print("\n=== INDIA-12 SUBSET BREAKDOWN ===")
    print(summary_df[summary_df["scope"] == "india12"].to_string(index=False))
    print("\n=== t+1 WEATHER-FUSED HYBRID SEED STABILITY ===")
    print(pd.DataFrame(seed_t1_metrics).to_string(index=False))
    print(f"\nSaved results -> {args.out_dir}")


if __name__ == "__main__":
    main()
