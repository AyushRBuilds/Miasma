"""Leak-free benchmark: XGBoost variants vs. STL-CNN-BiLSTM-AM vs. Naive Persistence.

Uses the exact same Worli 2021-2024 (train) vs. 2025 (test, 364 days) split and
the exact same measured-only mask from `raw_data/worli_2025.csv` as `02_train_model.py`
and `restore_v1.py`.

Strict anti-leakage rules:
  - Target is PM2.5 on day t.
  - All pollutant, weather, and STL resid features are strictly <= t-1 (never day t).
  - Early stopping uses an internal chronological validation fold (2024 inside 2021-2024),
    NEVER the 2025 test set. After picking best n_estimators on 2021-2023 -> 2024, each
    model is refit on full 2021-2024 and evaluated once on 2025.

Also evaluates direct multi-horizon XGBoost for t+1 .. t+7 to gauge readiness for a
Miasma-style 7-day forecast.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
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
SEED = 42
MISSING_TOKENS = {"", "none", "na", "n/a", "nan", "null", "-", "--", "..."}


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


def fit_eval_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    val_mask: np.ndarray,
    X_test: np.ndarray,
    params: dict,
    y_train_base: np.ndarray | None = None,
    y_test_base: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Tune n_estimators on internal 2024 val split, refit on 2021-2024, predict 2025."""
    tr_idx = ~val_mask
    va_idx = val_mask

    y_tr_target = y_train - y_train_base if y_train_base is not None else y_train

    es_model = XGBRegressor(
        n_estimators=1500,
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=SEED,
        n_jobs=-1,
        **params,
    )
    es_model.fit(
        X_train[tr_idx],
        y_tr_target[tr_idx],
        eval_set=[(X_train[va_idx], y_tr_target[va_idx])],
        verbose=False,
    )
    best_n = max(20, int(es_model.best_iteration) + 1)

    final_model = XGBRegressor(
        n_estimators=best_n,
        random_state=SEED,
        n_jobs=-1,
        **params,
    )
    final_model.fit(X_train, y_tr_target, verbose=False)
    pred = final_model.predict(X_test)
    if y_test_base is not None:
        pred = pred + y_test_base
    return pred.astype(np.float64), best_n


def build_base_frame(meta: dict) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{STATION}_daily_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    stl_mode = meta.get("stl_mode", "fast")
    stl_df = pd.read_csv(DATA_DIR / f"{STATION}_stl_{stl_mode}_cache.csv")[["trend", "seasonal", "resid"]]
    df = pd.concat([df, stl_df], axis=1)

    for lag in range(1, MAX_LAG + 1):
        df[f"{TARGET_COL}_lag{lag}"] = df[TARGET_COL].shift(lag)
    return df


def build_flattened_window_features(df: pd.DataFrame, feature_cols: list[str], window: int = 7) -> tuple[np.ndarray, np.ndarray, pd.Series, np.ndarray]:
    """Exact same (window x len(feature_cols)) past input tensor seen by STL-CNN-BiLSTM-AM."""
    df_valid = df.dropna(subset=feature_cols + [TARGET_COL]).reset_index(drop=True)
    x_mat = df_valid[feature_cols].to_numpy(dtype=np.float64)
    y_vec = df_valid[TARGET_COL].to_numpy(dtype=np.float64)
    dates = df_valid["date"]

    rows, ys, ds, bases = [], [], [], []
    for i in range(window, len(df_valid)):
        rows.append(x_mat[i - window : i].ravel())
        ys.append(y_vec[i])
        ds.append(dates.iloc[i])
        bases.append(y_vec[i - 1])
    return np.asarray(rows, dtype=np.float64), np.asarray(ys, dtype=np.float64), pd.Series(ds), np.asarray(bases, dtype=np.float64)


def build_rich_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Strictly causal engineered tabular features for predicting day t PM2.5."""
    out = pd.DataFrame({"date": df["date"], TARGET_COL: df[TARGET_COL]})
    exog_cols = [c for c in ["PM10", "NO", "NO2", "NH3", "SO2", "NOx", "CO", "Benzene", "RH", "WS", "WD", "SR", "BP", "AT"] if c in df.columns]

    # Target lags (1..14) and past differences
    for lag in range(1, 15):
        out[f"pm25_lag{lag}"] = df[TARGET_COL].shift(lag)
    out["pm25_diff_1_2"] = out["pm25_lag1"] - out["pm25_lag2"]
    out["pm25_diff_1_3"] = out["pm25_lag1"] - out["pm25_lag3"]
    out["pm25_diff_1_7"] = out["pm25_lag1"] - out["pm25_lag7"]

    # Rolling statistics strictly ending at t-1
    shifted_y = df[TARGET_COL].shift(1)
    for w in (3, 7, 14):
        out[f"pm25_roll_mean_{w}"] = shifted_y.rolling(w).mean()
        out[f"pm25_roll_std_{w}"] = shifted_y.rolling(w).std()
    out["pm25_lag1_minus_mean7"] = out["pm25_lag1"] - out["pm25_roll_mean_7"]
    out["pm25_ema_5"] = shifted_y.ewm(span=5, adjust=False).mean()

    # Causal STL components shifted by 1 (never day t's resid!)
    out["stl_seasonal_lag1"] = df["seasonal"].shift(1)
    out["stl_trend_lag1"] = df["trend"].shift(1)
    out["stl_resid_lag1"] = df["resid"].shift(1)
    out["stl_seasonal_delta"] = df["seasonal"] - df["seasonal"].shift(1)  # pure seasonal cycle known in advance

    # Exogenous pollutants & meteorology strictly at t-1 (and t-2 for key drivers)
    for col in exog_cols:
        out[f"{col}_lag1"] = df[col].shift(1)
    for col in ["PM10", "NO2", "SO2", "RH", "WS", "WD", "AT"]:
        if col in df.columns:
            out[f"{col}_lag2"] = df[col].shift(2)
            out[f"{col}_diff_1_2"] = df[col].shift(1) - df[col].shift(2)
            out[f"{col}_roll3"] = df[col].shift(1).rolling(3).mean()

    # Calendar features of target day t (always known in advance)
    doy = df["date"].dt.dayofyear
    dow = df["date"].dt.dayofweek
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    out["month"] = df["date"].dt.month

    feature_cols = [c for c in out.columns if c not in {"date", TARGET_COL}]
    return out, feature_cols


def run_multihorizon_check(rich_df: pd.DataFrame, feature_cols: list[str], params: dict) -> list[dict]:
    """Direct XGBoost delta forecasting for horizons h = 1..7 days ahead."""
    results = []
    for h in range(1, 8):
        tmp = rich_df.copy()
        tmp["target_h"] = tmp[TARGET_COL].shift(-h + 1)  # features are <= t-1, so h=1 predicts day t, h=7 predicts t+6
        tmp = tmp.dropna(subset=feature_cols + ["target_h", "pm25_lag1"]).reset_index(drop=True)

        tr = tmp[tmp["date"].dt.year <= TRAIN_END_YEAR]
        te = tmp[tmp["date"].dt.year == TEST_YEAR]
        val_mask = (tr["date"].dt.year == VAL_YEAR).to_numpy()

        X_tr = tr[feature_cols].to_numpy(dtype=np.float64)
        y_tr = tr["target_h"].to_numpy(dtype=np.float64)
        base_tr = tr["pm25_lag1"].to_numpy(dtype=np.float64)

        X_te = te[feature_cols].to_numpy(dtype=np.float64)
        y_te = te["target_h"].to_numpy(dtype=np.float64)
        base_te = te["pm25_lag1"].to_numpy(dtype=np.float64)

        pred, best_n = fit_eval_xgb(X_tr, y_tr, val_mask, X_te, params, y_train_base=base_tr, y_test_base=base_te)
        m_xgb = compute_metrics(y_te, pred)
        m_naive = compute_metrics(y_te, base_te)
        results.append(
            {
                "horizon": f"t+{h}",
                "n_trees": best_n,
                "xgb_rmse": m_xgb["rmse"],
                "xgb_mae": m_xgb["mae"],
                "xgb_r2": m_xgb["r2"],
                "naive_rmse": m_naive["rmse"],
                "naive_r2": m_naive["r2"],
                "beats_naive": m_xgb["rmse"] < m_naive["rmse"],
            }
        )
    return results


def main() -> None:
    meta = json.loads((ARTIFACTS_DIR / STATION / "meta.json").read_text(encoding="utf-8"))
    v1_feats: list[str] = meta["feature_cols"]
    base_df = build_base_frame(meta)

    # Exact test target alignment (2025-01-01 to 2025-12-30, 364 days)
    X_win, y_win, dates_win, base_win = build_flattened_window_features(base_df, v1_feats, window=int(meta["window_size"]))
    tr_win = (dates_win.dt.year <= TRAIN_END_YEAR).to_numpy()
    te_win = (dates_win.dt.year == TEST_YEAR).to_numpy()
    val_win = (dates_win.dt.year == VAL_YEAR).to_numpy()[tr_win]

    test_dates = dates_win[te_win].reset_index(drop=True)
    y_test = y_win[te_win]
    y_naive = base_win[te_win]
    measured_mask = load_measured_test_mask(STATION, test_dates, year=TEST_YEAR)

    # Align single-row lag1 features onto the exact same test_dates
    lag1_df = base_df[["date", TARGET_COL]].copy()
    lag1_df["_y_prev"] = base_df[TARGET_COL].shift(1)
    for c in v1_feats:
        lag1_df[c] = base_df[c].shift(1)
    lag1_df = lag1_df.dropna().reset_index(drop=True)
    l_tr = lag1_df[lag1_df["date"].dt.year <= TRAIN_END_YEAR]
    l_te = lag1_df[lag1_df["date"].isin(test_dates)].sort_values("date")
    assert len(l_te) == len(test_dates) and np.allclose(l_te[TARGET_COL].to_numpy(), y_test)
    assert np.allclose(l_te["_y_prev"].to_numpy(), y_naive)
    l_val_mask = (l_tr["date"].dt.year == VAL_YEAR).to_numpy()

    # Align rich features onto exact same test_dates
    rich_df, rich_cols = build_rich_features(base_df)
    rich_valid = rich_df.dropna(subset=rich_cols + [TARGET_COL]).reset_index(drop=True)
    r_tr = rich_valid[rich_valid["date"].dt.year <= TRAIN_END_YEAR]
    r_te = rich_valid[rich_valid["date"].isin(test_dates)].sort_values("date")
    assert len(r_te) == len(test_dates) and np.allclose(r_te[TARGET_COL].to_numpy(), y_test)
    r_val_mask = (r_tr["date"].dt.year == VAL_YEAR).to_numpy()

    xgb_params = {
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

    rows = []

    def record(name: str, y_pred: np.ndarray, note: str = "") -> None:
        m_all = compute_metrics(y_test, y_pred)
        m_meas = compute_metrics(y_test[measured_mask], y_pred[measured_mask]) if measured_mask is not None else {"rmse": None, "mae": None, "r2": None}
        rows.append(
            {
                "model": name,
                "all_rmse": m_all["rmse"],
                "all_mae": m_all["mae"],
                "all_r2": m_all["r2"],
                "meas_rmse": m_meas["rmse"],
                "meas_mae": m_meas["mae"],
                "meas_r2": m_meas["r2"],
                "note": note,
            }
        )

    # Saved STL-CNN-BiLSTM-AM (from meta.json, exact same 364 days & measured mask)
    m_dl = meta["metrics"]
    m_dl_m = meta["metrics_measured_only"]
    rows.append(
        {
            "model": "STL-CNN-BiLSTM-AM (saved v1)",
            "all_rmse": m_dl["rmse_ug_m3"],
            "all_mae": m_dl["mae_ug_m3"],
            "all_r2": m_dl["r2"],
            "meas_rmse": m_dl_m["rmse_ug_m3"],
            "meas_mae": m_dl_m["mae_ug_m3"],
            "meas_r2": m_dl_m["r2"],
            "note": "7x16 seq, tuned w/ 2025 val",
        }
    )

    # Naive Persistence
    record("Naive Persistence (y_hat=y[t-1])", y_naive, "baseline")

    # 1. XGBoost on exact same 16 features shifted to t-1
    pred_l, n_l = fit_eval_xgb(
        l_tr[v1_feats].to_numpy(dtype=np.float64),
        l_tr[TARGET_COL].to_numpy(dtype=np.float64),
        l_val_mask,
        l_te[v1_feats].to_numpy(dtype=np.float64),
        xgb_params,
    )
    record("XGBoost (raw, 16 feats @ t-1)", pred_l, f"n_trees={n_l}")

    # 2. XGBoost on flattened 7x16 window (exact same input tensor as CNN-BiLSTM-AM)
    pred_w, n_w = fit_eval_xgb(X_win[tr_win], y_win[tr_win], val_win, X_win[te_win], xgb_params)
    record("XGBoost (raw, 7x16 flat window)", pred_w, f"n_trees={n_w}")

    # 3. XGBoost on rich causal tabular features (raw target)
    pred_r, n_r = fit_eval_xgb(
        r_tr[rich_cols].to_numpy(dtype=np.float64),
        r_tr[TARGET_COL].to_numpy(dtype=np.float64),
        r_val_mask,
        r_te[rich_cols].to_numpy(dtype=np.float64),
        xgb_params,
    )
    record(f"XGBoost (raw, {len(rich_cols)} rich feats)", pred_r, f"n_trees={n_r}")

    # 4. XGBoost on exact same 16 features predicting delta y(t) - y(t-1)
    pred_ld, n_ld = fit_eval_xgb(
        l_tr[v1_feats].to_numpy(dtype=np.float64),
        l_tr[TARGET_COL].to_numpy(dtype=np.float64),
        l_val_mask,
        l_te[v1_feats].to_numpy(dtype=np.float64),
        xgb_delta_params,
        y_train_base=l_tr["_y_prev"].to_numpy(dtype=np.float64),
        y_test_base=y_naive,
    )
    record("XGBoost (delta, 16 feats @ t-1)", pred_ld, f"n_trees={n_ld}")

    # 5. XGBoost on flattened 7x16 window predicting delta
    pred_wd, n_wd = fit_eval_xgb(
        X_win[tr_win],
        y_win[tr_win],
        val_win,
        X_win[te_win],
        xgb_delta_params,
        y_train_base=base_win[tr_win],
        y_test_base=y_naive,
    )
    record("XGBoost (delta, 7x16 flat window)", pred_wd, f"n_trees={n_wd}")

    # 6. XGBoost on rich causal features predicting delta
    pred_rd, n_rd = fit_eval_xgb(
        r_tr[rich_cols].to_numpy(dtype=np.float64),
        r_tr[TARGET_COL].to_numpy(dtype=np.float64),
        r_val_mask,
        r_te[rich_cols].to_numpy(dtype=np.float64),
        xgb_delta_params,
        y_train_base=r_tr["pm25_lag1"].to_numpy(dtype=np.float64),
        y_test_base=y_naive,
    )
    record(f"XGBoost (delta, {len(rich_cols)} rich feats)", pred_rd, f"n_trees={n_rd}")

    summary = pd.DataFrame(rows)
    measured_count = int(measured_mask.sum()) if measured_mask is not None else 0
    print(f"=== WORLI 2025 LEAK-FREE BENCHMARK (All {len(y_test)} days | Measured-Only {measured_count} days) ===")
    print(f"Date span: {test_dates.min().date()} to {test_dates.max().date()}\n")
    print(summary.to_string(index=False))

    # Multi-horizon 7-day forecast check (Miasma README requirement)
    mh = pd.DataFrame(run_multihorizon_check(rich_valid, rich_cols, xgb_delta_params))
    print("\n=== DIRECT MULTI-HORIZON CHECK (XGBoost Delta, 2025 Test) ===")
    print(mh.to_string(index=False))

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = PLOTS_DIR / "xgboost_benchmark_summary.csv"
    summary.to_csv(out_csv, index=False)
    mh_csv = PLOTS_DIR / "xgboost_multihorizon_7day.csv"
    mh.to_csv(mh_csv, index=False)
    print(f"\nSaved: {out_csv}")
    print(f"Saved: {mh_csv}")


if __name__ == "__main__":
    main()
