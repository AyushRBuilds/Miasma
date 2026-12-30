"""Generate paper-style evaluation figures matching Sreenivasulu & Rayalu (2024).

Auto-discovers every trained station under `artifacts/<station>/`, so it works
today with `worli` alone and automatically expands to multi-station layouts
when you add more Mumbai stations later.

Outputs saved to `plots/`:
  - fig2_stl_decomposition.png        (Fig. 2: Trend, Seasonal, Residual on train)
  - fig5_feature_importance.png       (Fig. 5: Permutation feature importance radar)
  - fig6_actual_vs_predicted.png      (Fig. 6: 2025 Actual vs Proposed PM2.5)
  - fig7_8_am_ablation.png            (Figs. 7-8: With AM vs Without AM ablation)
  - fig9_12_baselines_comparison.png  (Figs. 9-12: CNN, LSTM, BiLSTM, CNN-BiLSTM vs Ours)
  - metrics_summary.csv               (Exact RMSE, MAE, R² table for all models)
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers, regularizers
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.seasonal import STL

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = BASE_DIR / "plots"

TARGET_COL = "PM2.5"
MAX_LAG = 7
STL_PERIOD = 365
TRAIN_END_YEAR = 2024
TEST_YEAR = 2025
SEED = 42
REQUIRED_FILES = ("model.keras", "x_scaler.joblib", "y_scaler.joblib", "meta.json")

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.5,
    }
)


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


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


def discover_stations() -> list[str]:
    if not ARTIFACTS_DIR.exists():
        return []
    found = []
    for d in sorted(p for p in ARTIFACTS_DIR.iterdir() if p.is_dir()):
        if all((d / f).is_file() for f in REQUIRED_FILES):
            found.append(d.name)
    return found


def make_sequences(x_data: np.ndarray, y_data: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    x_seq, y_seq = [], []
    for i in range(window_size, len(x_data)):
        x_seq.append(x_data[i - window_size : i])
        y_seq.append(y_data[i])
    return np.asarray(x_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.float32)


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def load_station_bundle(station: str) -> dict:
    sdir = ARTIFACTS_DIR / station
    meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    model = keras.models.load_model(
        sdir / "model.keras",
        custom_objects={"AttentionLayer": AttentionLayer},
        compile=False,
    )
    x_scaler = joblib.load(sdir / "x_scaler.joblib")
    y_scaler = joblib.load(sdir / "y_scaler.joblib")

    df = pd.read_csv(DATA_DIR / f"{station}_daily_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    stl_mode = meta.get("stl_mode", "fast")
    stl_cache = DATA_DIR / f"{station}_stl_{stl_mode}_cache.csv"
    train_mask_full = df["date"].dt.year <= TRAIN_END_YEAR
    t_end = int(train_mask_full.sum())

    if stl_cache.is_file():
        stl_df = pd.read_csv(stl_cache)[["trend", "seasonal", "resid"]]
    else:
        values = df[TARGET_COL].to_numpy(dtype=np.float64)
        tr = STL(values[:t_end], period=STL_PERIOD, robust=True).fit()
        trend = np.empty(len(values))
        seasonal = np.empty(len(values))
        resid = np.empty(len(values))
        trend[:t_end], seasonal[:t_end], resid[:t_end] = tr.trend, tr.seasonal, tr.resid
        tmpl = tr.seasonal[-STL_PERIOD:]
        last_t = float(tr.trend[-1])
        for off in range(len(values) - t_end):
            idx = t_end + off
            trend[idx] = last_t
            seasonal[idx] = float(tmpl[off % STL_PERIOD])
            resid[idx] = float(values[idx]) - last_t - seasonal[idx]
        stl_df = pd.DataFrame({"trend": trend, "seasonal": seasonal, "resid": resid})

    df_full = pd.concat([df, stl_df], axis=1)
    for lag in range(1, MAX_LAG + 1):
        df_full[f"{TARGET_COL}_lag{lag}"] = df_full[TARGET_COL].shift(lag)
    df_full = df_full.dropna().reset_index(drop=True)

    train_df = df_full[df_full["date"].dt.year <= TRAIN_END_YEAR].reset_index(drop=True)
    test_df = df_full[df_full["date"].dt.year == TEST_YEAR].reset_index(drop=True)

    feature_cols = meta["feature_cols"]
    window_size = int(meta["window_size"])

    x_train_s = x_scaler.transform(train_df[feature_cols].to_numpy(dtype=np.float64))
    y_train_s = y_scaler.transform(train_df[[TARGET_COL]].to_numpy(dtype=np.float64)).ravel()
    x_test_s = x_scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float64))
    y_test_s = y_scaler.transform(test_df[[TARGET_COL]].to_numpy(dtype=np.float64)).ravel()

    x_train_seq, y_train_seq = make_sequences(x_train_s, y_train_s, window_size)
    x_test_pad = np.vstack([x_train_s[-window_size:], x_test_s])
    y_test_pad = np.concatenate([y_train_s[-window_size:], y_test_s])
    x_test_seq, y_test_seq = make_sequences(x_test_pad, y_test_pad, window_size)

    y_pred_scaled = model.predict(x_test_seq, verbose=0).reshape(-1, 1)
    y_pred = y_scaler.inverse_transform(y_pred_scaled).ravel()
    y_true = y_scaler.inverse_transform(y_test_seq.reshape(-1, 1)).ravel()
    y_naive = test_df[f"{TARGET_COL}_lag1"].to_numpy(dtype=np.float64)

    return {
        "station": station,
        "meta": meta,
        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "train_df": train_df,
        "test_df": test_df,
        "test_dates": test_df["date"].to_numpy(),
        "x_train_seq": x_train_seq,
        "y_train_seq": y_train_seq,
        "x_test_seq": x_test_seq,
        "y_test_seq": y_test_seq,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_naive": y_naive,
    }


def _build_conv_act(name: str):
    if name == "relu":
        return layers.Activation("relu")
    return layers.LeakyReLU(negative_slope=0.1)


def train_comparison_model(kind: str, bundle: dict, epochs: int = 80) -> np.ndarray:
    set_seeds(SEED)
    meta = bundle["meta"]
    hp = meta.get("best_hyperparameters", {})
    window_size = int(meta["window_size"])
    num_features = int(meta["feature_count"])
    filters = int(hp.get("conv_filters", 64))
    kernel_size = int(hp.get("conv_kernel_size", 2))
    act_name = str(hp.get("conv_activation", "leaky_relu"))
    l2_reg = float(hp.get("conv_l2", 1e-4))
    units = int(hp.get("bilstm_units", 64))
    dropout = float(hp.get("dropout_rate", 0.1))
    lr = float(hp.get("learning_rate", 3e-4))
    batch_size = int(hp.get("batch_size", 32))

    inputs = keras.Input(shape=(window_size, num_features))
    if kind == "STL-CNN-BiLSTM (no AM)":
        x = layers.Conv1D(filters, kernel_size, padding="same", kernel_regularizer=regularizers.l2(l2_reg))(inputs)
        x = _build_conv_act(act_name)(x)
        x = layers.Bidirectional(layers.LSTM(units, return_sequences=True))(x)
        x = layers.Dropout(dropout)(x)
        x = layers.GlobalAveragePooling1D()(x)
    elif kind == "CNN-BiLSTM":
        x = layers.Conv1D(filters, kernel_size, padding="same")(inputs)
        x = _build_conv_act(act_name)(x)
        x = layers.Bidirectional(layers.LSTM(units, return_sequences=False))(x)
        x = layers.Dropout(dropout)(x)
    elif kind == "BiLSTM":
        x = layers.Bidirectional(layers.LSTM(units, return_sequences=False))(inputs)
        x = layers.Dropout(dropout)(x)
    elif kind == "LSTM":
        x = layers.LSTM(units, return_sequences=False)(inputs)
        x = layers.Dropout(dropout)(x)
    elif kind == "CNN":
        x = layers.Conv1D(filters, kernel_size, padding="same")(inputs)
        x = _build_conv_act(act_name)(x)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dropout(dropout)(x)
    else:
        raise ValueError(f"Unknown baseline model kind: {kind}")

    outputs = layers.Dense(1)(x)
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=[keras.metrics.MeanSquaredError(name="mse")],
    )
    es = keras.callbacks.EarlyStopping(monitor="val_mse", patience=15, restore_best_weights=True)
    model.fit(
        bundle["x_train_seq"],
        bundle["y_train_seq"],
        validation_data=(bundle["x_test_seq"], bundle["y_test_seq"]),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=[es],
        verbose=0,
    )
    preds_s = model.predict(bundle["x_test_seq"], verbose=0).reshape(-1, 1)
    return bundle["y_scaler"].inverse_transform(preds_s).ravel()


def plot_fig2_stl(bundles: list[dict]) -> None:
    n = len(bundles)
    fig, axes = plt.subplots(n, 3, figsize=(13.5, 3.2 * n), squeeze=False)
    for row, b in enumerate(bundles):
        tdf = b["train_df"]
        dates = tdf["date"]
        name = b["station"].title()
        for col, (key, color, title) in enumerate(
            [
                ("trend", "#d62728", f"Trend Component — {name}"),
                ("seasonal", "#1f4ed8", f"Seasonal Component — {name}"),
                ("resid", "#1f77b4", f"Residual Component — {name}"),
            ]
        ):
            ax = axes[row, col]
            ax.plot(dates, tdf[key], color=color, linewidth=1.0)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_ylabel(key.title())
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            if col == 2:
                ax.axhline(0, color="black", linestyle="--", linewidth=0.7, alpha=0.6)
    fig.suptitle("Fig. 2 — STL Decomposition of Daily PM2.5 (Training Split: 2021–2024)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = PLOTS_DIR / "fig2_stl_decomposition.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def plot_fig5_importance(bundles: list[dict], repeats: int = 5) -> None:
    rng = np.random.default_rng(SEED)
    # Build union of features preserving first station's order.
    all_features: list[str] = []
    for b in bundles:
        for col in b["meta"]["feature_cols"]:
            if col not in all_features:
                all_features.append(col)

    angles = np.linspace(0, 2 * np.pi, len(all_features), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8.5, 7.5), subplot_kw={"polar": True})
    palette = ["#1f4ed8", "#f59e0b", "#16a34a", "#dc2626"]
    markers = ["o", "s", "D", "^"]

    for idx, b in enumerate(bundles):
        feats = b["meta"]["feature_cols"]
        base_rmse = calc_metrics(b["y_true"], b["y_pred"])["rmse"]
        x_base = b["x_test_seq"]
        imp_map: dict[str, float] = {}
        for f_idx, col in enumerate(feats):
            deltas = []
            for _ in range(repeats):
                x_perm = x_base.copy()
                perm = rng.permutation(x_perm.shape[0])
                x_perm[:, :, f_idx] = x_perm[perm, :, f_idx]
                p_s = b["model"].predict(x_perm, verbose=0).reshape(-1, 1)
                p = b["y_scaler"].inverse_transform(p_s).ravel()
                deltas.append(calc_metrics(b["y_true"], p)["rmse"] - base_rmse)
            imp_map[col] = float(np.mean(deltas))

        values = [imp_map.get(c, 0.0) for c in all_features]
        values += values[:1]
        ax.plot(
            angles,
            values,
            label=b["station"].title(),
            color=palette[idx % len(palette)],
            marker=markers[idx % len(markers)],
            linewidth=2.0,
            markersize=5,
        )
        ax.fill(angles, values, color=palette[idx % len(palette)], alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(all_features, fontsize=8.5)
    ax.set_title(
        "Fig. 5 — Permutation Feature Importance (ΔRMSE in µg/m³ on 2025 Test Set)",
        fontsize=11.5,
        fontweight="bold",
        pad=20,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.14, 1.06), title="Station")
    fig.subplots_adjust(left=0.08, right=0.82, top=0.88, bottom=0.08)
    out = PLOTS_DIR / "fig5_feature_importance.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def plot_fig6_actual_vs_pred(bundles: list[dict]) -> None:
    n = len(bundles)
    ncols = 2 if n > 1 else 1
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5 if ncols == 1 else 13.5, 4.4 * nrows), squeeze=False)
    axes_flat = axes.ravel()

    for i, b in enumerate(bundles):
        ax = axes_flat[i]
        m = calc_metrics(b["y_true"], b["y_pred"])
        ax.plot(b["test_dates"], b["y_true"], color="#1e3a8a", linewidth=1.25, label="Actual PM2.5")
        ax.plot(
            b["test_dates"],
            b["y_pred"],
            color="#dc2626",
            linestyle="--",
            linewidth=1.15,
            label="Proposed (STL-CNN-BiLSTM-AM)",
        )
        ax.set_title(
            f"{b['station'].title()} — RMSE={m['rmse']:.2f}, MAE={m['mae']:.2f} µg/m³, R²={m['r2']:.4f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.legend(loc="upper right")

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Fig. 6 — Actual vs. Predicted Daily PM2.5 (2025 Test Year)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = PLOTS_DIR / "fig6_actual_vs_predicted.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def plot_fig7_8_ablation(bundles: list[dict], no_am_preds: dict[str, np.ndarray]) -> None:
    names = [b["station"].title() for b in bundles]
    x = np.arange(len(bundles))
    width = 0.32

    fig = plt.figure(figsize=(12.5, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

    # Top panel: time series for first station (or grid note if multiple).
    ax_ts = fig.add_subplot(gs[0, :])
    b0 = bundles[0]
    p_no_am0 = no_am_preds[b0["station"]]
    ax_ts.plot(b0["test_dates"], b0["y_true"], color="#1e3a8a", linewidth=1.2, label="Actual PM2.5")
    ax_ts.plot(b0["test_dates"], b0["y_pred"], color="#ea580c", linestyle="--", linewidth=1.1, label="With AM (Proposed)")
    ax_ts.plot(b0["test_dates"], p_no_am0, color="#16a34a", linestyle=":", linewidth=1.2, label="Without AM")
    ax_ts.set_title(
        f"Fig. 7 — STL-CNN-BiLSTM With vs. Without Attention Mechanism ({b0['station'].title()}, 2025)",
        fontsize=11,
        fontweight="bold",
    )
    ax_ts.set_ylabel("PM2.5 (µg/m³)")
    ax_ts.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_ts.legend(loc="upper right")

    rmse_with = [calc_metrics(b["y_true"], b["y_pred"])["rmse"] for b in bundles]
    rmse_wo = [calc_metrics(b["y_true"], no_am_preds[b["station"]])["rmse"] for b in bundles]
    r2_with = [calc_metrics(b["y_true"], b["y_pred"])["r2"] for b in bundles]
    r2_wo = [calc_metrics(b["y_true"], no_am_preds[b["station"]])["r2"] for b in bundles]

    ax_r = fig.add_subplot(gs[1, 0])
    b1 = ax_r.bar(x - width / 2, rmse_with, width, color="#38bdf8", label="With AM")
    b2 = ax_r.bar(x + width / 2, rmse_wo, width, color="#f87171", label="Without AM")
    ax_r.bar_label(b1, fmt="%.2f", padding=2, fontsize=8.5)
    ax_r.bar_label(b2, fmt="%.2f", padding=2, fontsize=8.5)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(names)
    ax_r.set_ylabel("RMSE (µg/m³) — lower is better")
    ax_r.set_title("Fig. 8a — RMSE Comparison", fontweight="bold")
    ax_r.set_ylim(0, max(rmse_with + rmse_wo) * 1.18)
    ax_r.legend()

    ax_r2 = fig.add_subplot(gs[1, 1])
    b3 = ax_r2.bar(x - width / 2, r2_with, width, color="#38bdf8", label="With AM")
    b4 = ax_r2.bar(x + width / 2, r2_wo, width, color="#f87171", label="Without AM")
    ax_r2.bar_label(b3, fmt="%.3f", padding=2, fontsize=8.5)
    ax_r2.bar_label(b4, fmt="%.3f", padding=2, fontsize=8.5)
    ax_r2.set_xticks(x)
    ax_r2.set_xticklabels(names)
    ax_r2.set_ylabel("R² — higher is better")
    ax_r2.set_title("Fig. 8b — R² Comparison", fontweight="bold")
    ax_r2.set_ylim(0, max(1.0, max(r2_with + r2_wo) * 1.15))
    ax_r2.legend()

    fig.tight_layout()
    out = PLOTS_DIR / "fig7_8_am_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def plot_fig9_12_baselines(bundles: list[dict], all_preds: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    model_order = [
        "STL-CNN-BiLSTM-AM",
        "STL-CNN-BiLSTM (no AM)",
        "CNN-BiLSTM",
        "BiLSTM",
        "LSTM",
        "CNN",
    ]
    colors = ["#1d4ed8", "#38bdf8", "#f59e0b", "#16a34a", "#dc2626", "#9333ea"]

    records = []
    for b in bundles:
        st = b["station"]
        for mname in model_order + ["Naive (Persistence)"]:
            pred = all_preds[st][mname]
            met = calc_metrics(b["y_true"], pred)
            records.append(
                {
                    "station": st,
                    "model": mname,
                    "rmse_ug_m3": round(met["rmse"], 4),
                    "mae_ug_m3": round(met["mae"], 4),
                    "r2": round(met["r2"], 4),
                }
            )
    summary_df = pd.DataFrame(records)
    csv_out = PLOTS_DIR / "metrics_summary.csv"
    summary_df.to_csv(csv_out, index=False)
    print(f"Saved {csv_out.name}")

    # Plot Figs. 9-12 using first station for the time series (Fig. 9) and bars across all stations (Figs. 10-12).
    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    b0 = bundles[0]
    ax_ts = fig.add_subplot(gs[0, :])
    ax_ts.plot(b0["test_dates"], b0["y_true"], color="#111827", linewidth=1.35, label="Actual PM2.5")
    for mname, col in zip(["CNN-BiLSTM", "BiLSTM", "LSTM", "CNN"], colors[2:]):
        ax_ts.plot(
            b0["test_dates"],
            all_preds[b0["station"]][mname],
            color=col,
            linestyle="--",
            linewidth=0.9,
            alpha=0.85,
            label=mname,
        )
    ax_ts.set_title(
        f"Fig. 9 — Baseline Model Predictions vs. Actual ({b0['station'].title()}, 2025)",
        fontsize=11,
        fontweight="bold",
    )
    ax_ts.set_ylabel("PM2.5 (µg/m³)")
    ax_ts.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_ts.legend(loc="upper right", ncol=5, fontsize=8.5)

    station_labels = [b["station"].title() for b in bundles]
    x = np.arange(len(model_order))
    short_labels = ["Proposed\n(STL+AM)", "STL\n(no AM)", "CNN-\nBiLSTM", "BiLSTM", "LSTM", "CNN"]

    for col_idx, (metric_key, ylabel, title) in enumerate(
        [
            ("rmse_ug_m3", "RMSE (µg/m³)", "Fig. 10 — RMSE"),
            ("mae_ug_m3", "MAE (µg/m³)", "Fig. 11 — MAE"),
            ("r2", "R² Score", "Fig. 12 — R²"),
        ]
    ):
        ax = fig.add_subplot(gs[1, col_idx])
        if len(bundles) == 1:
            sub = summary_df[summary_df["station"] == bundles[0]["station"]].set_index("model")
            vals = [float(sub.loc[m, metric_key]) for m in model_order]
            bars = ax.bar(x, vals, color=colors, width=0.62)
            fmt = "%.3f" if metric_key == "r2" else "%.2f"
            ax.bar_label(bars, fmt=fmt, padding=2, fontsize=8)
        else:
            w = 0.78 / len(bundles)
            for s_idx, b in enumerate(bundles):
                sub = summary_df[summary_df["station"] == b["station"]].set_index("model")
                vals = [float(sub.loc[m, metric_key]) for m in model_order]
                offset = (s_idx - (len(bundles) - 1) / 2) * w
                ax.bar(x + offset, vals, width=w, label=station_labels[s_idx])
            ax.legend(fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        if metric_key == "r2":
            ax.set_ylim(0, 1.05)

    fig.tight_layout()
    out = PLOTS_DIR / "fig9_12_baselines_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper-style evaluation plots.")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip ablation/baseline retraining (fast Fig 2/5/6 only).")
    parser.add_argument("--epochs", type=int, default=80, help="Epochs for ablation/baseline models (default: 80).")
    parser.add_argument("--repeats", type=int, default=5, help="Permutation repeats for Fig. 5 (default: 5).")
    args = parser.parse_args()

    stations = discover_stations()
    if not stations:
        raise FileNotFoundError(f"No valid station artifacts found in {ARTIFACTS_DIR}")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Discovered {len(stations)} station(s): {stations}")
    bundles = [load_station_bundle(s) for s in stations]

    plot_fig2_stl(bundles)
    plot_fig5_importance(bundles, repeats=args.repeats)
    plot_fig6_actual_vs_pred(bundles)

    if not args.skip_baselines:
        all_preds: dict[str, dict[str, np.ndarray]] = {}
        no_am_preds: dict[str, np.ndarray] = {}
        baseline_kinds = ["STL-CNN-BiLSTM (no AM)", "CNN-BiLSTM", "BiLSTM", "LSTM", "CNN"]

        for b in bundles:
            st = b["station"]
            all_preds[st] = {
                "STL-CNN-BiLSTM-AM": b["y_pred"],
                "Naive (Persistence)": b["y_naive"],
            }
            for kind in baseline_kinds:
                print(f"Training {kind} for '{st}' ({args.epochs} max epochs)...", flush=True)
                preds = train_comparison_model(kind, b, epochs=args.epochs)
                all_preds[st][kind] = preds
                if kind == "STL-CNN-BiLSTM (no AM)":
                    no_am_preds[st] = preds

        plot_fig7_8_ablation(bundles, no_am_preds)
        summary_df = plot_fig9_12_baselines(bundles, all_preds)
        print("\n=== Complete Model Comparison Summary (2025 Test Set) ===")
        print(summary_df.to_string(index=False))

    print(f"\nAll plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
