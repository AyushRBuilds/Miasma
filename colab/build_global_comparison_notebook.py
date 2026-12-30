"""Generate `colab/miasma_global_hybrid_vs_xgb.ipynb` (nbformat v4).

Builds a self-contained Google Colab T4 GPU notebook that trains and evaluates:
  1. Naive Persistence (y_hat[t+h] = y[t])
  2. Global XGBoost (delta) — matching production `backend/models_global/`
  3. STL-CNN-BiLSTM-AM (delta, Past-Only)
  4. STL-CNN-BiLSTM-AM (delta, Weather-Fused, 3 seeds: 42, 7, 123)
  5. Val-Tuned Ensemble Blend (XGBoost + Weather-Fused Hybrid)

on the exact 195,078-row / 122-zone global dataset (`global_daily_openmeteo.csv`,
10.2x more data than India-12) across PM2.5 horizons t+1..t+7 with zero test leakage.

Usage:
    python colab/build_global_comparison_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
NB_PATH = OUT_DIR / "miasma_global_hybrid_vs_xgb.ipynb"


def _lines(text: str) -> list[str]:
    text = text.strip("\n") + "\n"
    return [line + "\n" for line in text.split("\n")[:-1]]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


CELLS: list[dict] = [
    md(
        """
# Miasma — 10.2× Global Showdown: `XGBoost (delta)` vs. `STL-CNN-BiLSTM-AM`

Does giving the deep hybrid architecture (`STL-CNN-BiLSTM-AM`, Sreenivasulu & Rayalu 2024) **`10.2×` more training data** (**195,078 rows across 122 global zones** from `global_daily_openmeteo.csv`) let it catch up to or beat our production **Global `XGBoost (delta)`** across `t+1 .. t+7`?

### Experiment Protocol (Zero Test Leakage)
- **Dataset:** `global_daily_openmeteo.csv` (`122` zones × `1,599` daily rows = `195,078` rows, `2022-08-05` to `2026-12-20`)
- **Chronological Splits (identical to `backend/models_global/meta.json`):**
  - `train`: `target_date < 2025-12-26`
  - `val` *(early stopping & blend weight ONLY)*: `2025-12-26 .. 2026-06-23` (`180` days)
  - `full_train`: `target_date < 2026-06-24` (`train + val` refit)
  - `test` *(untouched holdout)*: `target_date >= 2026-06-24` (`180` days × `122` zones = **`21,960` targets/horizon**)
- **Models Evaluated on Both `Global-122` and `India-12` Subset:**
  1. `Naive Persistence`
  2. `Global XGBoost (delta)` (`t+1..t+7`)
  3. `STL-CNN-BiLSTM-AM (delta, Past-Only)` — strictly 7-day past window + causal per-zone STL
  4. `STL-CNN-BiLSTM-AM (delta, Weather-Fused)` — past sequence + equal future-weather & `lat/lon` context (`3` random seeds: `42, 7, 123`)
  5. `Val-Tuned Blend` (`XGB + Weather-Fused Hybrid`)

> **Before Running:** In Google Colab, select **Runtime → Change runtime type → T4 GPU**. Place `global_daily_openmeteo.csv` (`25.8 MB`) inside **any folder in your Google Drive** (for example `MyDrive/Miasa_Global_Colab/`). The notebook automatically mounts Drive, locates the CSV anywhere in `MyDrive` (up to 4 folders deep), and saves outputs beside it.
        """
    ),

    md("# 1. Environment, T4 GPU Check & Load `global_daily_openmeteo.csv`"),

    code(
        """
import json
import os
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "xgboost", "statsmodels", "scikit-learn", "seaborn"],
        check=True,
    )

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
import xgboost as xgb
from keras import layers, regularizers
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import STL
from xgboost import XGBRegressor

sns.set_style("whitegrid")
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

gpus = tf.config.list_physical_devices("GPU")
print(f"Running in Colab: {IN_COLAB} | TF={tf.__version__} | Keras={keras.__version__} | XGB={xgb.__version__}")
print(f"Detected GPUs   : {gpus}")
if not gpus:
    print("WARNING: No GPU detected! Switch Runtime -> T4 GPU in Colab for ~10x faster hybrid training.")
        """
    ),

    code(
        """
# Run configuration
SEEDS = (42, 7, 123)     # Evaluates multi-seed stability on Weather-Fused Hybrid
MAX_EPOCHS = 45          # EarlyStopping (patience=8) finds optimal epoch automatically
BATCH_SIZE = 256         # Fast batching across ~172k training windows
STL_PERIOD = 365
WINDOW = 7
HORIZONS = (1, 2, 3, 4, 5, 6, 7)
POLLUTANTS = ("pm2_5", "pm10", "no2", "so2", "o3")
INDIA_12_ZONES = frozenset({
    "ahmedabad", "bengaluru", "bkc", "borivali", "chennai", "colaba",
    "delhi", "hyderabad", "kolkata", "powai", "pune", "worli",
})

print(f"Config -> SEEDS={SEEDS}, MAX_EPOCHS={MAX_EPOCHS}, BATCH_SIZE={BATCH_SIZE}")
        """
    ),

    code(
        """
# Auto-locate `global_daily_openmeteo.csv` anywhere in Google Drive (or fallback to upload/local repo)
CSV_NAME = "global_daily_openmeteo.csv"

def _find_csv_in_drive(mydrive: Path, filename: str, max_depth: int = 4) -> Path | None:
    quick = [
        mydrive / "Miasa_Global_Colab" / filename,
        mydrive / "Miasa_Worli_Colab" / filename,
        mydrive / "Miasa" / filename,
        mydrive / "Colab Notebooks" / filename,
        mydrive / filename,
        Path("/content") / filename,
    ]
    for p in quick:
        if p.is_file():
            return p
    if not mydrive.exists():
        return None
    base_depth = len(mydrive.parts)
    for root, dirs, files_in_dir in os.walk(mydrive):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        if filename in files_in_dir:
            return Path(root) / filename
        if len(Path(root).parts) - base_depth >= max_depth:
            dirs[:] = []
    return None

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    MYDRIVE = Path("/content/drive/MyDrive")
    print(f"Searching Google Drive for `{CSV_NAME}`...")
    CSV_PATH = _find_csv_in_drive(MYDRIVE, CSV_NAME)
    if CSV_PATH is not None:
        DRIVE_ROOT = CSV_PATH.parent if str(CSV_PATH).startswith(str(MYDRIVE)) else MYDRIVE / "Miasa_Global_Colab"
        print(f"Found dataset -> {CSV_PATH}")
    else:
        from google.colab import files
        DRIVE_ROOT = MYDRIVE / "Miasa_Global_Colab"
        DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
        print(f"`{CSV_NAME}` not found in MyDrive. Please select it to upload (or add it to any folder in Drive):")
        uploaded = files.upload()
        CSV_PATH = Path("/content") / next(iter(uploaded.keys()))
    OUT_DIR = DRIVE_ROOT / "outputs"
else:
    repo_root = Path.cwd()
    if not (repo_root / "backend" / "data").exists():
        repo_root = repo_root.parent
    CSV_PATH = repo_root / "backend" / "data" / CSV_NAME
    OUT_DIR = repo_root / "benchmarks" / "plots" / "global_showdown"

OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Using CSV : {CSV_PATH}")
print(f"Output dir: {OUT_DIR}")
        """
    ),

    md("# 2. Dataset & Chronological Split Verification"),

    code(
        """
df_raw = pd.read_csv(CSV_PATH)
df_raw["date"] = pd.to_datetime(df_raw["date"]).dt.normalize()
df_raw = df_raw.sort_values(["zone", "date"]).reset_index(drop=True)

max_date = df_raw["date"].max()
test_start = max_date - pd.Timedelta(days=179)
val_start = test_start - pd.Timedelta(days=180)

print(f"Total rows : {len(df_raw):,} | Unique zones: {df_raw['zone'].nunique()} | Missing cells: {int(df_raw.isna().sum().sum())}")
print(f"Date range : {df_raw['date'].min().date()} .. {max_date.date()}")
print(f"Splits     : train < {val_start.date()} | val {val_start.date()}..{(test_start - pd.Timedelta(days=1)).date()} | test >= {test_start.date()}")
display(df_raw.head(3))
        """
    ),

    code(
        """
# Quick India-12 vs Rest-of-World PM2.5 distribution check across splits
df_raw["is_india12"] = df_raw["zone"].isin(INDIA_12_ZONES)
df_raw["split"] = np.where(df_raw["date"] >= test_start, "Test (>=2026-06-24)",
                  np.where(df_raw["date"] >= val_start, "Val (180d)", "Train"))

summary_stats = df_raw.groupby(["is_india12", "split"])["pm2_5"].agg(["count", "mean", "std", "median", "max"]).round(2)
print("PM2.5 (µg/m³) distribution — India-12 vs Global Zones:")
display(summary_stats)
        """
    ),

    md("# 3. Shared Utilities & Global `XGBoost (delta)` Baseline (`t+1..t+7`)"),

    code(
        """
def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }

def build_xgb_table(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    frames = []
    other_pollutants = [p for p in POLLUTANTS if p != "pm2_5"]
    for _, g in df.groupby("zone", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        out = pd.DataFrame({
            "date": g["date"],
            "target_date": g["date"].shift(-horizon),
            "zone": g["zone"],
            "lat": g["lat"].astype(float),
            "lon": g["lon"].astype(float),
            "base": g["pm2_5"].astype(float),
            "y_true": g["pm2_5"].shift(-horizon).astype(float),
        })
        out["delta"] = out["y_true"] - out["base"]
        ts = g["pm2_5"].astype(float)
        for lag in range(7):
            out[f"pm2_5_lag{lag}"] = ts.shift(lag)
        out["pm2_5_roll_mean_3"] = ts.rolling(3, min_periods=2).mean()
        out["pm2_5_roll_std_3"] = ts.rolling(3, min_periods=2).std().fillna(0.0)
        out["pm2_5_roll_mean_7"] = ts.rolling(7, min_periods=3).mean()
        out["pm2_5_roll_std_7"] = ts.rolling(7, min_periods=3).std().fillna(0.0)
        out["pm2_5_diff_0_1"] = out["pm2_5_lag0"] - out["pm2_5_lag1"]
        for other in other_pollutants:
            out[f"{other}_lag0"] = g[other].astype(float)

        wd0 = np.deg2rad(g["wd"].astype(float) % 360.0)
        out["at_0"], out["rh_0"], out["ws_0"] = g["at"].astype(float), g["rh"].astype(float), g["ws"].astype(float)
        out["wd_sin_0"], out["wd_cos_0"], out["bp_0"] = np.sin(wd0), np.cos(wd0), g["bp"].astype(float)

        at_f, rh_f = g["at"].shift(-horizon).astype(float), g["rh"].shift(-horizon).astype(float)
        ws_f, bp_f = g["ws"].shift(-horizon).astype(float), g["bp"].shift(-horizon).astype(float)
        wdf = np.deg2rad(g["wd"].shift(-horizon).astype(float) % 360.0)
        out["at_fut"], out["rh_fut"], out["ws_fut"] = at_f, rh_f, ws_f
        out["wd_sin_fut"], out["wd_cos_fut"], out["bp_fut"] = np.sin(wdf), np.cos(wdf), bp_f
        out["at_delta"], out["rh_delta"] = at_f - out["at_0"], rh_f - out["rh_0"]
        out["ws_delta"], out["bp_delta"] = ws_f - out["ws_0"], bp_f - out["bp_0"]

        td = pd.to_datetime(out["target_date"])
        doy, dow = td.dt.dayofyear.astype(float), td.dt.dayofweek.astype(float)
        out["doy_sin"], out["doy_cos"] = np.sin(2.0 * np.pi * doy / 365.25), np.cos(2.0 * np.pi * doy / 365.25)
        out["dow_sin"], out["dow_cos"] = np.sin(2.0 * np.pi * dow / 7.0), np.cos(2.0 * np.pi * dow / 7.0)
        out["month"] = td.dt.month.astype(float)
        frames.append(out)
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["target_date", "base", "y_true", "delta", "pm2_5_lag0"])
    return combined.sort_values(["date", "zone"]).reset_index(drop=True)
        """
    ),

    code(
        """
XGB_PARAMS = {
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 25,
    "subsample": 0.8,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.5,
    "reg_lambda": 5.0,
    "tree_method": "hist",
}

exclude = {"date", "target_date", "zone", "base", "y_true", "delta"}
xgb_res = {}

for h in HORIZONS:
    t0 = time.perf_counter()
    tbl = build_xgb_table(df_raw, h)
    feat_cols = [c for c in tbl.columns if c not in exclude]

    tr = tbl[tbl["target_date"] < val_start]
    va = tbl[(tbl["target_date"] >= val_start) & (tbl["target_date"] < test_start)]
    full = tbl[tbl["target_date"] < test_start]
    te = tbl[tbl["target_date"] >= test_start]

    es = XGBRegressor(n_estimators=1500, early_stopping_rounds=50, eval_metric="rmse", random_state=42, n_jobs=-1, **XGB_PARAMS)
    es.fit(tr[feat_cols].to_numpy(np.float32), tr["delta"].to_numpy(np.float32),
           eval_set=[(va[feat_cols].to_numpy(np.float32), va["delta"].to_numpy(np.float32))], verbose=False)
    best_n = max(20, int(es.best_iteration) + 1)
    va_pred = np.maximum(0.0, va["base"].to_numpy(np.float64) + es.predict(va[feat_cols].to_numpy(np.float32)))

    final = XGBRegressor(n_estimators=best_n, random_state=42, n_jobs=-1, **XGB_PARAMS)
    final.fit(full[feat_cols].to_numpy(np.float32), full["delta"].to_numpy(np.float32), verbose=False)
    te_pred = np.maximum(0.0, te["base"].to_numpy(np.float64) + final.predict(te[feat_cols].to_numpy(np.float32)))

    va_df = pd.DataFrame({
        "zone": va["zone"].to_numpy(),
        "target_date": pd.to_datetime(va["target_date"]).dt.normalize(),
        "y_true": va["y_true"].to_numpy(np.float64),
        "base": va["base"].to_numpy(np.float64),
        "pred_xgb": va_pred,
    })
    te_df = pd.DataFrame({
        "zone": te["zone"].to_numpy(),
        "target_date": pd.to_datetime(te["target_date"]).dt.normalize(),
        "y_true": te["y_true"].to_numpy(np.float64),
        "base": te["base"].to_numpy(np.float64),
        "pred_xgb": te_pred,
    })
    m_all = metrics_dict(te_df["y_true"].to_numpy(), te_pred)
    m_naive = metrics_dict(te_df["y_true"].to_numpy(), te_df["base"].to_numpy())
    in_m = te_df["zone"].isin(INDIA_12_ZONES).to_numpy()
    m_in = metrics_dict(te_df["y_true"].to_numpy()[in_m], te_pred[in_m])

    print(f"XGBoost PM2.5 t+{h} | trees={best_n:4d} | Global RMSE={m_all['rmse']:.4f} (R2={m_all['r2']:.4f}) vs Naive={m_naive['rmse']:.4f} | India-12={m_in['rmse']:.4f} ({time.perf_counter()-t0:.1f}s)")
    xgb_res[h] = {"best_trees": best_n, "val_df": va_df, "test_df": te_df, "global": m_all, "naive": m_naive, "india12": m_in}
        """
    ),

    md("# 4. Leak-Free Per-Zone Causal STL & Contiguous 3D Sequence Builder"),

    code(
        """
def add_causal_zone_stl(df: pd.DataFrame, cutoff_date: pd.Timestamp, period: int = STL_PERIOD) -> pd.DataFrame:
    out_frames = []
    for _, g in df.groupby("zone", sort=True):
        g = g.sort_values("date").reset_index(drop=True).copy()
        values = g["pm2_5"].to_numpy(dtype=np.float64)
        train_n = int((g["date"] < cutoff_date).sum())
        fit_res = STL(values[:train_n], period=period, robust=True).fit()

        trend = np.empty(len(values), dtype=np.float64)
        seasonal = np.empty(len(values), dtype=np.float64)
        resid = np.empty(len(values), dtype=np.float64)
        trend[:train_n], seasonal[:train_n], resid[:train_n] = fit_res.trend, fit_res.seasonal, fit_res.resid

        cycle = fit_res.seasonal[-period:]
        last_trend = float(fit_res.trend[-1])
        for offset in range(len(values) - train_n):
            idx = train_n + offset
            s_val = float(cycle[offset % period])
            trend[idx], seasonal[idx], resid[idx] = last_trend, s_val, float(values[idx]) - last_trend - s_val

        g["stl_trend"], g["stl_seasonal"], g["stl_resid"] = trend, seasonal, resid
        out_frames.append(g)
    return pd.concat(out_frames, ignore_index=True)

def build_dl_tensors(df_with_stl: pd.DataFrame) -> dict:
    seq_list, ctx_list, base_list, ytrue_list, delta_list = [], [], [], [], []
    orig_list, tdate_list, zones_list = [], [], []
    tw_l, vw_l, fw_l, tew_l = [], [], [], []
    val_ns, test_ns = np.datetime64(val_start), np.datetime64(test_start)

    for zone, g in df_with_stl.groupby("zone", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates_np = g["date"].to_numpy()
        pm = g["pm2_5"].to_numpy(np.float64)
        wd_rad = np.deg2rad(g["wd"].to_numpy(np.float64) % 360.0)
        doy = g["date"].dt.dayofyear.to_numpy(np.float64)
        dow = g["date"].dt.dayofweek.to_numpy(np.float64)

        seq_feats = np.column_stack([
            pm, g["pm10"], g["no2"], g["so2"], g["o3"],
            g["stl_trend"], g["stl_seasonal"], g["stl_resid"],
            g["at"], g["rh"], g["ws"], np.sin(wd_rad), np.cos(wd_rad), g["bp"],
            np.sin(2.0 * np.pi * doy / 365.25), np.cos(2.0 * np.pi * doy / 365.25),
            g["date"].dt.month,
        ]).astype(np.float64)

        m = n - WINDOW
        sw = np.lib.stride_tricks.sliding_window_view(seq_feats[: n - 1], window_shape=WINDOW, axis=0)
        z_seq = np.transpose(sw, (0, 2, 1))
        origins = np.arange(WINDOW - 1, n - 1)

        z_ctx = np.zeros((m, 7, 17), dtype=np.float64)
        z_base = pm[origins]
        z_ytrue = np.zeros((m, 7), dtype=np.float64)
        z_delta = np.zeros((m, 7), dtype=np.float64)
        z_tdates = np.empty((m, 7), dtype="datetime64[ns]")
        z_tw = np.zeros((m, 7), dtype=np.float32)
        z_vw = np.zeros((m, 7), dtype=np.float32)
        z_fw = np.zeros((m, 7), dtype=np.float32)
        z_tew = np.zeros((m, 7), dtype=np.float32)

        at_a, rh_a, ws_a, bp_a = g["at"].to_numpy(np.float64), g["rh"].to_numpy(np.float64), g["ws"].to_numpy(np.float64), g["bp"].to_numpy(np.float64)
        wds, wdc = np.sin(wd_rad), np.cos(wd_rad)
        doys, doyc = np.sin(2.0 * np.pi * doy / 365.25), np.cos(2.0 * np.pi * doy / 365.25)
        dows, dowc = np.sin(2.0 * np.pi * dow / 7.0), np.cos(2.0 * np.pi * dow / 7.0)
        mon = g["date"].dt.month.to_numpy(np.float64)
        lat_v, lon_v = float(g["lat"].iloc[0]), float(g["lon"].iloc[0])

        for k, h in enumerate(HORIZONS):
            t_idx = origins + h
            valid = t_idx < n
            safe = np.minimum(t_idx, n - 1)
            z_tdates[:, k] = dates_np[safe]
            z_ytrue[:, k] = np.where(valid, pm[safe], 0.0)
            z_delta[:, k] = np.where(valid, pm[safe] - z_base, 0.0)
            ctx_k = np.column_stack([
                at_a[safe], rh_a[safe], ws_a[safe], wds[safe], wdc[safe], bp_a[safe],
                at_a[safe] - at_a[origins], rh_a[safe] - rh_a[origins],
                ws_a[safe] - ws_a[origins], bp_a[safe] - bp_a[origins],
                doys[safe], doyc[safe], dows[safe], dowc[safe], mon[safe],
                np.full(m, lat_v), np.full(m, lon_v),
            ])
            z_ctx[:, k, :] = np.where(valid[:, None], ctx_k, 0.0)
            td = dates_np[safe]
            z_tw[:, k] = (valid & (td < val_ns)).astype(np.float32)
            z_vw[:, k] = (valid & (td >= val_ns) & (td < test_ns)).astype(np.float32)
            z_fw[:, k] = (valid & (td < test_ns)).astype(np.float32)
            z_tew[:, k] = (valid & (td >= test_ns)).astype(np.float32)

        seq_list.append(z_seq); ctx_list.append(z_ctx); base_list.append(z_base)
        ytrue_list.append(z_ytrue); delta_list.append(z_delta)
        orig_list.append(dates_np[origins]); tdate_list.append(z_tdates); zones_list.append(np.full(m, zone, dtype=object))
        tw_l.append(z_tw); vw_l.append(z_vw); fw_l.append(z_fw); tew_l.append(z_tew)

    return {
        "X_seq": np.concatenate(seq_list), "X_ctx": np.concatenate(ctx_list),
        "base": np.concatenate(base_list), "y_true": np.concatenate(ytrue_list),
        "delta": np.concatenate(delta_list), "origin_dates": np.concatenate(orig_list),
        "target_dates": np.concatenate(tdate_list), "zones": np.concatenate(zones_list),
        "train_w": np.concatenate(tw_l), "val_w": np.concatenate(vw_l),
        "full_w": np.concatenate(fw_l), "test_w": np.concatenate(tew_l),
    }

t0 = time.perf_counter()
df_s1 = add_causal_zone_stl(df_raw, val_start)
df_s2 = add_causal_zone_stl(df_raw, test_start)
tensors_s1 = build_dl_tensors(df_s1)
tensors_s2 = build_dl_tensors(df_s2)
print(f"Causal STL & 3D sequence tensors built in {time.perf_counter()-t0:.1f}s")
print(f"Shapes -> X_seq: {tensors_s2['X_seq'].shape} | X_ctx: {tensors_s2['X_ctx'].shape} | test_samples(t+1): {int(tensors_s2['test_w'][:,0].sum()):,}")
        """
    ),

    md("# 5. `STL-CNN-BiLSTM-AM (delta)` Architecture & Trainer"),

    code(
        """
@keras.utils.register_keras_serializable(package="miasma_global", name="AttentionLayer")
class AttentionLayer(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True
    def build(self, input_shape):
        d = int(input_shape[-1])
        self.W = self.add_weight(name="att_weight", shape=(d, 1), initializer="glorot_uniform", trainable=True)
        self.b = self.add_weight(name="att_bias", shape=(1,), initializer="zeros", trainable=True)
        super().build(input_shape)
    def call(self, inputs):
        score = tf.tanh(tf.matmul(inputs, self.W) + self.b)
        weights = tf.nn.softmax(score, axis=1)
        return tf.reduce_sum(inputs * weights, axis=1)
    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])

def build_hybrid_multihorizon(f_seq: int, f_ctx: int, weather_fused: bool) -> keras.Model:
    seq_in = keras.Input(shape=(WINDOW, f_seq), name="past_sequence")
    mask_in = keras.Input(shape=(7,), name="target_mask")

    x = layers.Conv1D(64, 3, padding="same", activation="relu", kernel_regularizer=regularizers.l2(1e-4))(seq_in)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)  # cuDNN-compatible on T4
    x = layers.Dropout(0.2)(x)
    past_ctx = AttentionLayer()(x)

    inputs = [seq_in]
    if weather_fused:
        ctx_in = keras.Input(shape=(7, f_ctx), name="future_weather_ctx")
        inputs.append(ctx_in)
        rep = layers.RepeatVector(7)(past_ctx)
        merged = layers.Concatenate(axis=-1)([rep, ctx_in])
        h_repr = layers.TimeDistributed(layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)))(merged)
        h_repr = layers.Dropout(0.2)(h_repr)
        raw_pred = layers.Reshape((7,))(layers.TimeDistributed(layers.Dense(1))(h_repr))
    else:
        h_repr = layers.Dense(64, activation="relu")(past_ctx)
        raw_pred = layers.Dense(7)(h_repr)

    masked_pred = layers.Multiply()([raw_pred, mask_in])
    inputs.append(mask_in)
    model = keras.Model(inputs=inputs, outputs=masked_pred)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model

def scale_tensors(t: dict, cutoff_ts: pd.Timestamp, w_key: str):
    fit_rows = t["origin_dates"] < np.datetime64(cutoff_ts)
    n, w, f_s = t["X_seq"].shape
    _, h_d, f_c = t["X_ctx"].shape

    sc_seq = StandardScaler().fit(t["X_seq"][fit_rows].reshape(-1, f_s))
    X_seq_s = sc_seq.transform(t["X_seq"].reshape(-1, f_s)).reshape(n, w, f_s).astype(np.float32)

    sc_ctx = StandardScaler().fit(t["X_ctx"][t[w_key] > 0.5])
    X_ctx_s = sc_ctx.transform(t["X_ctx"].reshape(-1, f_c)).reshape(n, h_d, f_c).astype(np.float32)

    mu, sig = np.zeros(h_d), np.ones(h_d)
    for k in range(h_d):
        vals = t["delta"][t[w_key][:, k] > 0.5, k]
        mu[k], sig[k] = float(np.mean(vals)), max(float(np.std(vals)), 1e-6)
    d_s = ((t["delta"] - mu[None, :]) / sig[None, :]).astype(np.float32)
    return X_seq_s, X_ctx_s, d_s, mu, sig

def fit_eval_hybrid(weather_fused: bool, seed: int = 42, verbose: int = 2) -> dict:
    t0 = time.perf_counter()
    X_seq1, X_ctx1, d_s1, mu1, sig1 = scale_tensors(tensors_s1, val_start, "train_w")
    tr_idx = np.where(tensors_s1["train_w"].sum(axis=1) > 0)[0]
    va_idx = np.where(tensors_s1["val_w"].sum(axis=1) > 0)[0]

    def pack(Xs, Xc, W, idx):
        return [Xs[idx], Xc[idx], W[idx]] if weather_fused else [Xs[idx], W[idx]]

    set_seeds(seed)
    m1 = build_hybrid_multihorizon(X_seq1.shape[2], X_ctx1.shape[2], weather_fused)
    cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    hist = m1.fit(
        pack(X_seq1, X_ctx1, tensors_s1["train_w"], tr_idx), d_s1[tr_idx] * tensors_s1["train_w"][tr_idx],
        validation_data=(pack(X_seq1, X_ctx1, tensors_s1["val_w"], va_idx), d_s1[va_idx] * tensors_s1["val_w"][va_idx]),
        epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, shuffle=True, callbacks=[cb], verbose=verbose,
    )
    best_ep = max(2, int(np.argmin(hist.history["val_loss"])) + 1)
    ones_va = np.ones((len(va_idx), 7), dtype=np.float32)
    va_pred_s = m1.predict(pack(X_seq1, X_ctx1, ones_va, va_idx), batch_size=512, verbose=0)
    va_pm = np.maximum(0.0, tensors_s1["base"][va_idx, None] + va_pred_s * sig1[None, :] + mu1[None, :])

    # Stage 2 refit < test_start
    X_seq2, X_ctx2, d_s2, mu2, sig2 = scale_tensors(tensors_s2, test_start, "full_w")
    full_idx = np.where(tensors_s2["full_w"].sum(axis=1) > 0)[0]
    te_idx = np.where(tensors_s2["test_w"].sum(axis=1) > 0)[0]

    set_seeds(seed)
    m2 = build_hybrid_multihorizon(X_seq2.shape[2], X_ctx2.shape[2], weather_fused)
    m2.fit(pack(X_seq2, X_ctx2, tensors_s2["full_w"], full_idx), d_s2[full_idx] * tensors_s2["full_w"][full_idx],
           epochs=best_ep, batch_size=BATCH_SIZE, shuffle=True, verbose=0)
    ones_te = np.ones((len(te_idx), 7), dtype=np.float32)
    te_pred_s = m2.predict(pack(X_seq2, X_ctx2, ones_te, te_idx), batch_size=512, verbose=0)
    te_pm = np.maximum(0.0, tensors_s2["base"][te_idx, None] + te_pred_s * sig2[None, :] + mu2[None, :])

    print(f"Finished {'Weather-Fused' if weather_fused else 'Past-Only'} (seed={seed}, best_ep={best_ep}) in {time.perf_counter()-t0:.1f}s")
    return {"best_epoch": best_ep, "history": hist.history, "va_idx": va_idx, "va_pm": va_pm, "te_idx": te_idx, "te_pm": te_pm}
        """
    ),

    md("# 6. Train `STL-CNN-BiLSTM-AM (Past-Only)` & `(Weather-Fused, 3 Seeds)`"),

    code(
        """
print("Training Challenger 1: Past-Only STL-CNN-BiLSTM-AM (seed=42)...")
past_run = fit_eval_hybrid(weather_fused=False, seed=42, verbose=2)
        """
    ),

    code(
        """
print(f"Training Challenger 2: Weather-Fused STL-CNN-BiLSTM-AM across seeds={SEEDS}...")
fused_runs = [fit_eval_hybrid(weather_fused=True, seed=s, verbose=2 if i == 0 else 0) for i, s in enumerate(SEEDS)]

va_fused_avg = np.mean([r["va_pm"] for r in fused_runs], axis=0)
te_fused_avg = np.mean([r["te_pm"] for r in fused_runs], axis=0)
        """
    ),

    md("# 7. Align Test Predictions, Fit Val-Tuned Blend & Score Global vs India-12"),

    code(
        """
def extract_h(t: dict, idx: np.ndarray, pred_mat: np.ndarray, w_key: str, h_idx: int) -> pd.DataFrame:
    mask = t[w_key][idx, h_idx] > 0.5
    ri = idx[mask]
    return pd.DataFrame({
        "zone": t["zones"][ri],
        "target_date": pd.to_datetime(t["target_dates"][ri, h_idx]).normalize(),
        "y_true": t["y_true"][ri, h_idx],
        "base": t["base"][ri],
        "pred": pred_mat[mask, h_idx],
    })

summary_rows = []
seed_t1_rows = []
for s_val, r in zip(SEEDS, fused_runs):
    s_tbl = extract_h(tensors_s2, r["te_idx"], r["te_pm"], "test_w", 0)
    seed_t1_rows.append({"seed": s_val, "best_epoch": r["best_epoch"], **metrics_dict(s_tbl["y_true"].to_numpy(), s_tbl["pred"].to_numpy())})

merged_by_h = {}
for h_idx, h in enumerate(HORIZONS):
    va_xgb = xgb_res[h]["val_df"]
    te_xgb = xgb_res[h]["test_df"]
    va_fused = extract_h(tensors_s1, fused_runs[0]["va_idx"], va_fused_avg, "val_w", h_idx)
    te_past = extract_h(tensors_s2, past_run["te_idx"], past_run["te_pm"], "test_w", h_idx)
    te_fused = extract_h(tensors_s2, fused_runs[0]["te_idx"], te_fused_avg, "test_w", h_idx)

    va_m = va_xgb.merge(va_fused[["zone", "target_date", "pred"]], on=["zone", "target_date"], how="inner")
    ws = np.linspace(0.0, 1.0, 101)
    best_w = float(ws[int(np.argmin([np.sqrt(mean_squared_error(va_m["y_true"], w * va_m["pred_xgb"] + (1.0 - w) * va_m["pred"])) for w in ws]))])

    te_m = (
        te_xgb.merge(te_past[["zone", "target_date", "pred"]].rename(columns={"pred": "pred_past"}), on=["zone", "target_date"])
        .merge(te_fused[["zone", "target_date", "pred"]].rename(columns={"pred": "pred_fused"}), on=["zone", "target_date"])
    )
    te_m["pred_blend"] = best_w * te_m["pred_xgb"] + (1.0 - best_w) * te_m["pred_fused"]
    merged_by_h[h] = te_m

    for scope_name, mask in [("global", np.ones(len(te_m), dtype=bool)), ("india12", te_m["zone"].isin(INDIA_12_ZONES).to_numpy())]:
        y_t = te_m["y_true"].to_numpy()[mask]
        for model_label, col, note in [
            ("Naive Persistence", "base", "baseline"),
            ("XGBoost (delta)", "pred_xgb", f"trees={xgb_res[h]['best_trees']}"),
            ("Hybrid (Past-Only)", "pred_past", f"ep={past_run['best_epoch']}"),
            ("Hybrid (Weather-Fused)", "pred_fused", f"ep={[r['best_epoch'] for r in fused_runs]}"),
            ("Blend (XGB + Weather-Fused)", "pred_blend", f"w_xgb={best_w:.2f}"),
        ]:
            m = metrics_dict(y_t, te_m[col].to_numpy()[mask])
            summary_rows.append({"scope": scope_name, "horizon": h, "model": model_label, "samples": int(mask.sum()), **m, "note": note})

summary_df = pd.DataFrame(summary_rows)
seed_df = pd.DataFrame(seed_t1_rows)

print("=== t+1 RANDOM SEED STABILITY (WEATHER-FUSED HYBRID, 122 GLOBAL ZONES) ===")
display(seed_df)
print("\\n=== GLOBAL 122-ZONE PM2.5 SHOWDOWN (21,960 SAMPLES/HORIZON) ===")
display(summary_df[summary_df["scope"] == "global"].pivot(index="horizon", columns="model", values="rmse"))
print("\\n=== INDIA-12 SUBSET SHOWDOWN (2,160 SAMPLES/HORIZON) ===")
display(summary_df[summary_df["scope"] == "india12"].pivot(index="horizon", columns="model", values="rmse"))
        """
    ),

    md("# 8. Comparison Plots & Save Outputs Back to Drive"),

    code(
        """
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
styles = [
    ("Naive Persistence", {"color": "#64748b", "ls": "--", "marker": "o"}),
    ("XGBoost (delta)", {"color": "#051F20", "ls": "-", "marker": "s", "lw": 2.4}),
    ("Hybrid (Past-Only)", {"color": "#d97706", "ls": "-.", "marker": "^", "lw": 2.0}),
    ("Hybrid (Weather-Fused)", {"color": "#105243", "ls": "-", "marker": "D", "lw": 2.2}),
    ("Blend (XGB + Weather-Fused)", {"color": "#4f46e5", "ls": ":", "marker": "*", "lw": 2.2}),
]
for scope, ax in [("global", axes[0]), ("india12", axes[1])]:
    sub = summary_df[summary_df["scope"] == scope]
    for name, st in styles:
        m_df = sub[sub["model"] == name].sort_values("horizon")
        ax.plot(m_df["horizon"], m_df["rmse"], label=name, **st)
    ax.set_title("Global (122 Zones · 21,960 Test Rows/h)" if scope == "global" else "India-12 Reference Subset (2,160 Test Rows/h)")
    ax.set_xlabel("Horizon (Days Ahead)")
    ax.set_ylabel("Untouched Test RMSE (µg/m³)")
    ax.set_xticks(HORIZONS)
    ax.legend(fontsize=8)

fig.suptitle("10.2× Data Global Showdown: XGBoost vs. STL-CNN-BiLSTM-AM", fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "global_hybrid_vs_xgb_horizons.png", dpi=160)
plt.show()
        """
    ),

    code(
        """
# Training convergence curves & Worli/Delhi sample trace at t+1
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
axes[0].plot(past_run["history"]["loss"], label="Past-Only Train", color="#d97706", ls="--")
axes[0].plot(past_run["history"]["val_loss"], label="Past-Only Val", color="#d97706")
axes[0].plot(fused_runs[0]["history"]["loss"], label="Weather-Fused Train", color="#105243", ls="--")
axes[0].plot(fused_runs[0]["history"]["val_loss"], label="Weather-Fused Val", color="#105243")
axes[0].set_title("Stage-1 Convergence (Masked MSE on Z-Scored Deltas)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE Loss")
axes[0].legend(fontsize=8)

delhi = merged_by_h[1][merged_by_h[1]["zone"] == "delhi"].sort_values("target_date").tail(60)
axes[1].plot(delhi["target_date"], delhi["y_true"], label="Actual PM2.5", color="#0f172a", lw=2)
axes[1].plot(delhi["target_date"], delhi["pred_xgb"], label="XGBoost (delta)", color="#051F20", ls="--")
axes[1].plot(delhi["target_date"], delhi["pred_fused"], label="Hybrid (Weather-Fused)", color="#105243")
axes[1].set_title("Delhi t+1 Holdout Trace (Last 60 Test Days)")
axes[1].tick_params(axis="x", rotation=25)
axes[1].set_ylabel("PM2.5 (µg/m³)")
axes[1].legend(fontsize=8)

fig.tight_layout()
fig.savefig(OUT_DIR / "global_convergence_and_delhi_trace.png", dpi=160)
plt.show()

summary_df.to_csv(OUT_DIR / "global_hybrid_vs_xgb_summary.csv", index=False)
(OUT_DIR / "global_hybrid_vs_xgb_summary.json").write_text(
    json.dumps({"t1_seed_stability": seed_t1_rows, "rows": summary_rows}, indent=2),
    encoding="utf-8",
)
print(f"Saved summary CSV, JSON & PNG figures to -> {OUT_DIR}")
        """
    ),
]


def main() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": CELLS,
    }
    NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated {NB_PATH} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
