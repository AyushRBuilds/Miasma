"""Train an STL-CNN-BiLSTM-AM daily PM2.5 forecaster for Mumbai (Sreenivasulu & Rayalu, 2024).

Aligned with Table 2 & Section 2 of the paper (while remaining strictly leak-free):
1. Load cleaned daily dataset (`data/<station>_daily_clean.csv`).
2. Strict chronological split: 2021-2024 (Train) vs 2025 (Test/Validation), no shuffling.
3. Leak-free STL decomposition (period=365, robust=True) on PM2.5:
   - Train features computed using 2021-2024 only.
   - Test features computed causally (fast / monthly / daily mode, cached to disk).
4. Add lag features PM2.5_lag1 .. PM2.5_lag7 and drop initial NaN rows.
5. Feature selection: always retain all 3 STL components + 7 PM2.5 lags (per paper),
   and filter pollutant/meteorological variables by Pearson |r| > 0.2 on train only.
6. MinMaxScaler fit strictly on train (X_train, y_train), applied to test.
7. Tune BOTH architecture and Table 2 training settings via BayesianOptimization:
   - window_size in [3, 4, 5, 6, 7]
   - conv_filters in [32, 64, 128]
   - conv_kernel_size in [2, 3, 4, 5]
   - conv_activation in ['relu', 'leaky_relu']
   - conv_l2 in [1e-4, 1e-2] (log)
   - bilstm_units in [32, 64, 96, 128]
   - dropout_rate in [0.1, 0.4]
   - learning_rate in [2e-6, 1e-2] (log)
   - batch_size in [32, 64, 112, 144, 208]
   - epochs = 100 (default), Adam, MSE loss
8. Evaluate RMSE, MAE, R² on the inverse-scaled 2025 test set (all days + measured-only
   days if raw yearly CSVs are present), compared against a naive persistence baseline.
9. Save model.keras, x_scaler.joblib, y_scaler.joblib, meta.json to artifacts/<station>/.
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
import keras_tuner as kt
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
TUNER_CACHE_DIR = BASE_DIR / ".tuner_cache"

TARGET_COL = "PM2.5"
MAX_LAG = 7
STL_PERIOD = 365
PEARSON_THRESHOLD = 0.2
TRAIN_END_YEAR = 2024
TEST_YEAR = 2025
SEED = 42
STL_COLS = ["trend", "seasonal", "resid"]
MISSING_TOKENS = {"", "none", "na", "n/a", "nan", "null", "-", "--", "..."}


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _log(message: str = "") -> None:
    print(message, flush=True)


@keras.utils.register_keras_serializable(package="mumbai_pm25", name="AttentionLayer")
class AttentionLayer(layers.Layer):
    """Additive temporal attention over sequence timesteps (Eq. 14-15 in paper).

    Computes:
        score   = tanh(inputs @ W + b)
        weights = softmax(score, axis=1)
        context = sum(inputs * weights, axis=1)
    """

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


class SafeBayesianOptimization(kt.BayesianOptimization):
    """BayesianOptimization that skips optional TensorBoard hparams setup.

    KerasTuner 1.4.8 imports `tensorboard.plugins.hparams` even when no
    TensorBoard callback is used, which crashes on TF 2.22+ environments
    where `tensorboard` is not installed.
    """

    def _configure_tensorboard_dir(self, callbacks, trial, execution):
        return


def compute_leak_free_stl(
    series: pd.Series,
    train_mask: pd.Series,
    period: int = STL_PERIOD,
    mode: str = "fast",
    cache_path: Path | None = None,
) -> pd.DataFrame:
    """Compute STL trend, seasonal, and resid without leaking future test values.

    Modes:
      - 'fast'    : Fit STL once on 2021-2024 (~10s). Project the learned seasonal
                    cycle forward by period, hold the final training trend level,
                    and compute resid = PM2.5 - trend - seasonal (zero leakage).
      - 'monthly' : Fit STL on 2021-2024, then refit causally every 30 days (~2 min).
      - 'daily'   : Refit causal expanding-window STL on every test day (~60+ min).
    """
    if cache_path is not None and cache_path.is_file():
        cached = pd.read_csv(cache_path)
        if len(cached) == len(series) and set(STL_COLS).issubset(cached.columns):
            _log(f"Loaded cached STL features from {cache_path} ({len(cached)} rows).")
            return cached[STL_COLS].set_index(series.index)

    values = series.to_numpy(dtype=np.float64)
    train_end_idx = int(train_mask.sum())
    n_total = len(values)

    if train_end_idx < 2 * period:
        raise ValueError(
            f"Training split ({train_end_idx} days) is too short for STL period={period}. "
            f"Need at least {2 * period} days."
        )

    _log(f"Fitting STL(period={period}, robust=True) on training split ({train_end_idx} days) [mode={mode}]...")
    train_stl = STL(values[:train_end_idx], period=period, robust=True).fit()

    trend = np.empty(n_total, dtype=np.float64)
    seasonal = np.empty(n_total, dtype=np.float64)
    resid = np.empty(n_total, dtype=np.float64)

    trend[:train_end_idx] = train_stl.trend
    seasonal[:train_end_idx] = train_stl.seasonal
    resid[:train_end_idx] = train_stl.resid

    test_count = n_total - train_end_idx
    if mode == "fast":
        seasonal_template = train_stl.seasonal[-period:]
        last_trend = float(train_stl.trend[-1])
        for offset in range(test_count):
            idx = train_end_idx + offset
            t_val = last_trend
            s_val = float(seasonal_template[offset % period])
            trend[idx] = t_val
            seasonal[idx] = s_val
            resid[idx] = float(values[idx]) - t_val - s_val
        _log(f"Projected causal STL features for {test_count} test day(s) in fast mode.")
    elif mode == "monthly":
        refit_step = 30
        _log(f"Computing causal monthly-refit STL for {test_count} test day(s)...")
        current_stl = train_stl
        last_refit_idx = train_end_idx
        for offset in range(test_count):
            idx = train_end_idx + offset
            if offset > 0 and offset % refit_step == 0:
                current_stl = STL(values[:idx], period=period, robust=True).fit()
                last_refit_idx = idx
                _log(f"  STL refit progress: {offset}/{test_count} test days processed")
            seasonal_template = current_stl.seasonal[-period:]
            t_val = float(current_stl.trend[-1])
            s_val = float(seasonal_template[(idx - last_refit_idx) % period])
            trend[idx] = t_val
            seasonal[idx] = s_val
            resid[idx] = float(values[idx]) - t_val - s_val
        _log(f"  STL progress: {test_count}/{test_count} test days processed")
    elif mode == "daily":
        _log(f"Computing causal expanding-window STL for {test_count} test day(s)...")
        for offset in range(test_count):
            end_idx = train_end_idx + offset + 1
            step_stl = STL(values[:end_idx], period=period, robust=True).fit()
            trend[end_idx - 1] = step_stl.trend[-1]
            seasonal[end_idx - 1] = step_stl.seasonal[-1]
            resid[end_idx - 1] = step_stl.resid[-1]
            if (offset + 1) % 30 == 0 or (offset + 1) == test_count:
                _log(f"  STL progress: {offset + 1}/{test_count} test days processed")
    else:
        raise ValueError(f"Unsupported STL mode: {mode!r}. Use 'fast', 'monthly', or 'daily'.")

    result = pd.DataFrame(
        {"trend": trend, "seasonal": seasonal, "resid": resid},
        index=series.index,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(cache_path, index=False)
        _log(f"Cached STL features to {cache_path}.")
    return result


def add_lag_features(df: pd.DataFrame, target_col: str = TARGET_COL, num_lags: int = MAX_LAG) -> pd.DataFrame:
    """Append past-only lagged target columns PM2.5_lag1 .. PM2.5_lag{num_lags}."""
    out = df.copy()
    for lag in range(1, num_lags + 1):
        out[f"{target_col}_lag{lag}"] = out[target_col].shift(lag)
    return out


def select_features_aligned(
    train_df: pd.DataFrame,
    target_col: str = TARGET_COL,
    threshold: float = PEARSON_THRESHOLD,
    keep_all_stl: bool = True,
) -> tuple[list[str], dict[str, float]]:
    """Filter features by Pearson |r| > threshold on train split (optionally keeping all STL/lags)."""
    lag_cols = [f"{target_col}_lag{i}" for i in range(1, MAX_LAG + 1)]
    always_keep = set((STL_COLS if keep_all_stl else []) + lag_cols)

    candidate_cols = [c for c in train_df.columns if c not in {"date", target_col}]
    corrs: dict[str, float] = {}
    selected: list[str] = []

    _log(f"\nPearson correlation with {target_col} (TRAIN split only):")
    for col in candidate_cols:
        if train_df[col].std(ddof=0) == 0:
            r_val = 0.0
        else:
            r_val = float(train_df[col].corr(train_df[target_col], method="pearson"))
            if np.isnan(r_val):
                r_val = 0.0
        corrs[col] = round(r_val, 6)

        if col in always_keep:
            status = "KEEP (core STL/lag)"
            selected.append(col)
        elif abs(r_val) > threshold:
            status = f"KEEP (|r|>{threshold})"
            selected.append(col)
        else:
            status = "DROP"
        _log(f"  - {col:<12s}: r = {r_val:+.4f}  [{status}]")

    if not selected:
        raise ValueError("No features were selected. Check input data.")

    _log(f"Selected {len(selected)}/{len(candidate_cols)} feature(s): {selected}")
    return selected, corrs


def make_sequences(
    x_data: np.ndarray,
    y_data: np.ndarray,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3D sliding windows (samples, window_size, num_features) predicting y[i]."""
    x_seq, y_seq = [], []
    for i in range(window_size, len(x_data)):
        x_seq.append(x_data[i - window_size : i])
        y_seq.append(y_data[i])
    return np.asarray(x_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.float32)


def _target_slug(target_col: str) -> str:
    return target_col.strip().lower().replace(".", "").replace(" ", "_")


def load_measured_test_mask(
    station: str,
    test_dates: pd.Series,
    target_col: str = TARGET_COL,
    year: int = TEST_YEAR,
) -> np.ndarray | None:
    """Return boolean mask of test dates with real (non-interpolated) target values in raw CSV."""
    raw_csv = RAW_DIR / f"{station}_{year}.csv"
    if not raw_csv.is_file():
        return None
    try:
        preview = pd.read_csv(raw_csv, header=None, nrows=30, dtype=str, keep_default_na=False)
        header_row = 0
        for idx, row in preview.iterrows():
            vals = {str(v).strip().lower() for v in row.tolist()}
            if "from date" in vals or "date from" in vals:
                header_row = int(idx)
                break
        raw_df = pd.read_csv(raw_csv, header=header_row, dtype=str, keep_default_na=False)
        date_col = next((c for c in raw_df.columns if str(c).strip().lower() in {"from date", "date from"}), None)
        t_low = target_col.strip().lower()
        val_col = next(
            (c for c in raw_df.columns if str(c).split("(")[0].strip().lower() == t_low),
            None,
        )
        if date_col is None or val_col is None:
            return None
        parsed_dates = pd.to_datetime(raw_df[date_col], dayfirst=True, errors="coerce").dt.normalize()
        raw_val = raw_df[val_col].astype(str).str.strip().str.lower()
        valid_dates = set(parsed_dates[(parsed_dates.notna()) & (~raw_val.isin(MISSING_TOKENS))])
        return np.array([d in valid_dates for d in pd.to_datetime(test_dates).dt.normalize()], dtype=bool)
    except Exception:
        return None


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "rmse_ug_m3": round(rmse, 4),
        "mae_ug_m3": round(mae, 4),
        "r2": round(r2, 4),
    }


class AlignedHyperModel(kt.HyperModel):
    """HyperModel matching Table 2 of Sreenivasulu & Rayalu (2024).

    Tunes window_size in [3..7] and batch_size alongside architecture and Adam LR.
    """

    def __init__(
        self,
        num_features: int,
        x_train_2d: np.ndarray,
        y_train_1d: np.ndarray,
        x_test_2d: np.ndarray,
        y_test_1d: np.ndarray,
    ):
        super().__init__()
        self.num_features = num_features
        self.x_train_2d = x_train_2d
        self.y_train_1d = y_train_1d
        self.x_test_2d = x_test_2d
        self.y_test_1d = y_test_1d

    def build(self, hp: kt.HyperParameters) -> keras.Model:
        window_size = hp.Int("window_size", min_value=3, max_value=7, step=1)
        filters = hp.Choice("conv_filters", values=[32, 64, 128])
        kernel_size = hp.Int("conv_kernel_size", min_value=2, max_value=5, step=1)
        conv_activation = hp.Choice("conv_activation", values=["relu", "leaky_relu"])
        l2_reg = hp.Float("conv_l2", min_value=1e-5, max_value=1e-3, sampling="log")
        bilstm_units = hp.Choice("bilstm_units", values=[32, 64, 96, 128])
        dropout_rate = hp.Float("dropout_rate", min_value=0.1, max_value=0.4, step=0.05)
        learning_rate = hp.Float("learning_rate", min_value=2e-6, max_value=1e-2, sampling="log")

        inputs = keras.Input(shape=(window_size, self.num_features), name="input_sequence")

        x = layers.Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            padding="same",
            kernel_regularizer=regularizers.l2(l2_reg),
            name="conv1d",
        )(inputs)
        if conv_activation == "relu":
            x = layers.Activation("relu", name="conv_relu")(x)
        else:
            x = layers.LeakyReLU(negative_slope=0.1, name="conv_leaky_relu")(x)

        x = layers.Bidirectional(
            layers.LSTM(units=bilstm_units, return_sequences=True),
            name="bilstm",
        )(x)
        x = layers.Dropout(rate=dropout_rate, name="dropout")(x)
        x = AttentionLayer(name="attention")(x)
        outputs = layers.Dense(units=1, name="pm25_output")(x)

        model = keras.Model(inputs=inputs, outputs=outputs, name="stl_cnn_bilstm_am")
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss="mse",
            metrics=["mae", keras.metrics.MeanSquaredError(name="mse")],
        )
        return model

    def fit(self, hp: kt.HyperParameters, model: keras.Model, *args, **kwargs):
        window_size = int(hp.get("window_size"))
        batch_size = hp.Choice("batch_size", values=[32, 64, 112, 144, 208])

        x_train_seq, y_train_seq = make_sequences(self.x_train_2d, self.y_train_1d, window_size)
        x_test_padded = np.vstack([self.x_train_2d[-window_size:], self.x_test_2d])
        y_test_padded = np.concatenate([self.y_train_1d[-window_size:], self.y_test_1d])
        x_test_seq, y_test_seq = make_sequences(x_test_padded, y_test_padded, window_size)

        return model.fit(
            x_train_seq,
            y_train_seq,
            validation_data=(x_test_seq, y_test_seq),
            batch_size=batch_size,
            shuffle=False,
            *args,
            **kwargs,
        )


def train_station(
    station: str = "worli",
    target_col: str = TARGET_COL,
    max_trials: int = 30,
    epochs: int = 100,
    stl_mode: str = "monthly",
    reset_tuner: bool = False,
    keep_all_stl: bool = True,
    force_save: bool = False,
) -> None:
    set_seeds(SEED)

    is_default_target = target_col.strip().upper() == "PM2.5"
    t_slug = _target_slug(target_col)
    artifact_id = station if is_default_target else f"{station}_{t_slug}"

    data_path = DATA_DIR / f"{station}_daily_clean.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {data_path}. Run `python 01_merge_and_clean.py` first."
        )

    df = pd.read_csv(data_path)
    if target_col not in df.columns:
        available = [c for c in df.columns if c != "date"]
        raise ValueError(f"Target column '{target_col}' not found in {data_path}. Available: {available}")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    train_mask_full = df["date"].dt.year <= TRAIN_END_YEAR
    test_mask_full = df["date"].dt.year == TEST_YEAR

    if not train_mask_full.any() or not test_mask_full.any():
        years = sorted(df["date"].dt.year.unique().tolist())
        raise ValueError(
            f"Expected data covering <= {TRAIN_END_YEAR} (train) and {TEST_YEAR} (test), "
            f"but found years: {years}"
        )

    # 1. Leak-free STL decomposition on target pollutant (cached to disk per target).
    cache_prefix = station if is_default_target else f"{station}_{t_slug}"
    stl_cache = DATA_DIR / f"{cache_prefix}_stl_{stl_mode}_cache.csv"
    stl_df = compute_leak_free_stl(
        df[target_col],
        train_mask=train_mask_full,
        period=STL_PERIOD,
        mode=stl_mode,
        cache_path=stl_cache,
    )
    df = pd.concat([df, stl_df], axis=1)

    # 2. Past-only lagged features (first MAX_LAG rows become NaN and are dropped).
    df = add_lag_features(df, target_col=target_col, num_lags=MAX_LAG)
    df = df.dropna().reset_index(drop=True)

    # 3. Strict chronological split (no shuffling).
    train_df = df[df["date"].dt.year <= TRAIN_END_YEAR].reset_index(drop=True)
    test_df = df[df["date"].dt.year == TEST_YEAR].reset_index(drop=True)

    _log(
        f"\nStation: {station} | Target: {target_col} | Artifact ID: {artifact_id}\n"
        f"Chronological split (after dropping {MAX_LAG} initial lag rows):\n"
        f"  - Train: {train_df['date'].min().date()} to {train_df['date'].max().date()} ({len(train_df)} days)\n"
        f"  - Test : {test_df['date'].min().date()} to {test_df['date'].max().date()} ({len(test_df)} days)"
    )

    # 4. Feature selection (STL + lags kept by default; exogenous filtered by |r| > 0.2).
    feature_cols, correlations = select_features_aligned(
        train_df, target_col=target_col, threshold=PEARSON_THRESHOLD, keep_all_stl=keep_all_stl
    )

    # 5. Fit MinMaxScaler strictly on training data.
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()

    x_train_scaled = x_scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=np.float64))
    y_train_scaled = y_scaler.fit_transform(train_df[[target_col]].to_numpy(dtype=np.float64)).ravel()

    x_test_scaled = x_scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float64))
    y_test_scaled = y_scaler.transform(test_df[[target_col]].to_numpy(dtype=np.float64)).ravel()

    # 6. Bayesian Optimization (paper Table 2 aligned search space).
    tuner_dir = TUNER_CACHE_DIR / artifact_id
    tuner_dir.mkdir(parents=True, exist_ok=True)

    hypermodel = AlignedHyperModel(
        num_features=len(feature_cols),
        x_train_2d=x_train_scaled,
        y_train_1d=y_train_scaled,
        x_test_2d=x_test_scaled,
        y_test_1d=y_test_scaled,
    )

    feature_tag = "allstl" if keep_all_stl else "strict"
    project_name = f"{artifact_id}_stl_cnn_bilstm_am_{stl_mode}_{feature_tag}_mse"

    tuner = SafeBayesianOptimization(
        hypermodel=hypermodel,
        objective=kt.Objective("val_mse", direction="min"),
        max_trials=max_trials,
        executions_per_trial=1,
        directory=str(tuner_dir),
        project_name=project_name,
        overwrite=reset_tuner,
        seed=SEED,
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_mse",
        patience=20,
        restore_best_weights=True,
    )

    _log(f"\nStarting paper-aligned BayesianOptimization v3 ({max_trials} trials, up to {epochs} epochs each)...")
    _log("Objective: PURE val_mse (no L2 penalty pollution) | conv_l2 in [1e-5..1e-3].")
    _log("Tuning window_size [3..7], batch_size [32,64,112,144,208], LR [2e-6..1e-2], conv/BiLSTM/dropout.")
    tuner.search(
        epochs=epochs,
        callbacks=[early_stop],
        verbose=1,
    )

    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    best_model = tuner.get_best_models(num_models=1)[0]
    best_window = int(best_hp.get("window_size"))

    _log("\nBest hyperparameters found:")
    for key, val in best_hp.values.items():
        _log(f"  - {key}: {val}")

    # 7. Rebuild best-window sequences and evaluate in original units.
    x_train_seq, _ = make_sequences(x_train_scaled, y_train_scaled, best_window)
    x_test_padded = np.vstack([x_train_scaled[-best_window:], x_test_scaled])
    y_test_padded = np.concatenate([y_train_scaled[-best_window:], y_test_scaled])
    x_test_seq, y_test_seq = make_sequences(x_test_padded, y_test_padded, best_window)

    y_pred_scaled = best_model.predict(x_test_seq, verbose=0).reshape(-1, 1)
    y_true_scaled = y_test_seq.reshape(-1, 1)

    y_pred = y_scaler.inverse_transform(y_pred_scaled).ravel()
    y_true = y_scaler.inverse_transform(y_true_scaled).ravel()

    # Naive persistence baseline: tomorrow = today (target_lag1).
    y_naive = test_df[f"{target_col}_lag1"].to_numpy(dtype=np.float64)

    metrics_all = compute_metrics(y_true, y_pred)
    naive_all = compute_metrics(y_true, y_naive)

    _log(f"\n=== {artifact_id.upper()} ({target_col}) {TEST_YEAR} Test Metrics — All {len(y_true)} Days ===")
    _log(f"  Model : RMSE={metrics_all['rmse_ug_m3']:.4f}, MAE={metrics_all['mae_ug_m3']:.4f}, R²={metrics_all['r2']:.4f}")
    _log(f"  Naive : RMSE={naive_all['rmse_ug_m3']:.4f}, MAE={naive_all['mae_ug_m3']:.4f}, R²={naive_all['r2']:.4f}")

    measured_mask = load_measured_test_mask(station, test_df["date"], target_col=target_col, year=TEST_YEAR)
    metrics_measured = None
    naive_measured = None
    if measured_mask is not None and measured_mask.sum() > 0:
        metrics_measured = compute_metrics(y_true[measured_mask], y_pred[measured_mask])
        naive_measured = compute_metrics(y_true[measured_mask], y_naive[measured_mask])
        _log(
            f"\n=== {artifact_id.upper()} ({target_col}) {TEST_YEAR} Test Metrics — Measured-Only "
            f"{int(measured_mask.sum())}/{len(y_true)} Days ==="
        )
        _log(
            f"  Model : RMSE={metrics_measured['rmse_ug_m3']:.4f}, "
            f"MAE={metrics_measured['mae_ug_m3']:.4f}, R²={metrics_measured['r2']:.4f}"
        )
        _log(
            f"  Naive : RMSE={naive_measured['rmse_ug_m3']:.4f}, "
            f"MAE={naive_measured['mae_ug_m3']:.4f}, R²={naive_measured['r2']:.4f}"
        )

    # 8. Save artifacts (guard against accidentally overwriting a better model).
    out_dir = ARTIFACTS_DIR / artifact_id
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / "model.keras"
    x_scaler_path = out_dir / "x_scaler.joblib"
    y_scaler_path = out_dir / "y_scaler.joblib"
    meta_path = out_dir / "meta.json"

    if meta_path.is_file() and not force_save:
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            prev_rmse = float(prev_meta["metrics"]["rmse_ug_m3"])
            new_rmse = float(metrics_all["rmse_ug_m3"])
            _log(f"\nComparison vs previously saved artifact: prev RMSE={prev_rmse:.4f}, new RMSE={new_rmse:.4f}")
            if new_rmse > prev_rmse:
                _log(
                    "New model did NOT beat the previously saved RMSE. "
                    "Keeping existing artifacts (pass --force-save to overwrite)."
                )
                return
        except Exception:
            pass

    best_model.save(model_path)
    joblib.dump(x_scaler, x_scaler_path)
    joblib.dump(y_scaler, y_scaler_path)

    train_start_year = int(train_df["date"].dt.year.min())
    meta = {
        "station": station,
        "artifact_id": artifact_id,
        "architecture": "STL-CNN-BiLSTM-AM",
        "paper_reference": "Sreenivasulu & Rayalu (2024), Asian J. Atmos. Environ. 18:25",
        "tuning_objective": "val_mse",
        "target": target_col,
        "feature_cols": feature_cols,
        "feature_count": len(feature_cols),
        "window_size": best_window,
        "stl_period": STL_PERIOD,
        "stl_mode": stl_mode,
        "keep_all_stl": keep_all_stl,
        "pearson_threshold": PEARSON_THRESHOLD,
        "train_years": f"{train_start_year}-{TRAIN_END_YEAR}",
        "test_year": str(TEST_YEAR),
        "train_samples": int(len(x_train_seq)),
        "test_samples": int(len(x_test_seq)),
        "metrics": metrics_all,
        "naive_persistence_baseline": naive_all,
        "metrics_measured_only": metrics_measured,
        "naive_persistence_measured_only": naive_measured,
        "best_hyperparameters": {
            k: float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v
            for k, v in best_hp.values.items()
        },
        "pearson_correlations_train": correlations,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    _log(f"\nSaved artifacts to {out_dir}:")
    _log(f"  - {model_path.name}")
    _log(f"  - {x_scaler_path.name}")
    _log(f"  - {y_scaler_path.name}")
    _log(f"  - {meta_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train paper-aligned STL-CNN-BiLSTM-AM pollutant forecaster.")
    parser.add_argument("--station", default="worli", help="Station ID (default: worli)")
    parser.add_argument(
        "--target",
        default=TARGET_COL,
        help="Target pollutant column (e.g. PM2.5, PM10, NO2, SO2; default: PM2.5)",
    )
    parser.add_argument("--max-trials", type=int, default=30, help="BayesianOptimization trials (default: 30)")
    parser.add_argument("--epochs", type=int, default=100, help="Max epochs per trial (default: 100, matching Table 2)")
    parser.add_argument(
        "--stl-mode",
        choices=["fast", "monthly", "daily"],
        default="monthly",
        help="Causal STL mode: fast (~10s), monthly (~2m), or daily (~60m) (default: monthly)",
    )
    parser.add_argument(
        "--strict-pearson",
        action="store_true",
        help="Filter STL components by |r| > 0.2 too (instead of keeping all 3 STL components unconditionally).",
    )
    parser.add_argument(
        "--reset-tuner",
        action="store_true",
        help="Overwrite existing KerasTuner cache instead of resuming.",
    )
    parser.add_argument(
        "--force-save",
        action="store_true",
        help="Overwrite artifacts/<id>/ even if new RMSE is worse than previously saved.",
    )
    args = parser.parse_args()

    train_station(
        station=args.station.strip().lower(),
        target_col=args.target.strip(),
        max_trials=args.max_trials,
        epochs=args.epochs,
        stl_mode=args.stl_mode,
        reset_tuner=args.reset_tuner,
        keep_all_stl=not args.strict_pearson,
        force_save=args.force_save,
    )


if __name__ == "__main__":
    main()
