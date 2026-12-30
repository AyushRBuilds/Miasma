"""Individual terminal commands walking through the Worli CPCB 2021-2025 CSV pipeline.

Usage:
    python -m benchmarks.demo_worli raw
    python -m benchmarks.demo_worli clean
    python -m benchmarks.demo_worli stl
    python -m benchmarks.demo_worli features
    python -m benchmarks.demo_worli train_xgb
    python -m benchmarks.demo_worli predict [--date 2025-11-15]
    python -m benchmarks.demo_worli compare
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

BENCH_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BENCH_DIR / "raw_data"
DATA_DIR = BENCH_DIR / "data"
ARTIFACTS_DIR = BENCH_DIR / "artifacts" / "worli"
PLOTS_DIR = BENCH_DIR / "plots"
MISSING_TOKENS = {"", "none", "na", "n/a", "nan", "null", "-", "--", "..."}


def _banner(num: int, title: str, subtitle: str = "") -> None:
    bar = "=" * 74
    print(f"\n{bar}")
    print(f"  STEP {num}: {title}")
    if subtitle:
        print(f"  {subtitle}")
    print(bar)


def _next_cmd(cmd: str) -> None:
    print(f"\n  Next command ->  {cmd}\n")


def _load_merged_df() -> tuple[pd.DataFrame, dict]:
    meta = json.loads((ARTIFACTS_DIR / "meta.json").read_text(encoding="utf-8"))
    df = pd.read_csv(DATA_DIR / "worli_daily_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    stl = pd.read_csv(DATA_DIR / "worli_stl_fast_cache.csv")[["trend", "seasonal", "resid"]]
    df = pd.concat([df, stl], axis=1)
    for lag in range(1, 8):
        df[f"PM2.5_lag{lag}"] = df["PM2.5"].shift(lag)
    return df, meta


def _make_windows(df: pd.DataFrame, feat_cols: list[str], window: int = 7):
    clean = df.dropna(subset=feat_cols + ["PM2.5"]).reset_index(drop=True)
    xm = clean[feat_cols].to_numpy(dtype=np.float64)
    yv = clean["PM2.5"].to_numpy(dtype=np.float64)
    ds = clean["date"].reset_index(drop=True)
    xs, ys, bases, out_d = [], [], [], []
    for i in range(window, len(clean)):
        xs.append(xm[i - window : i])
        ys.append(yv[i])
        bases.append(yv[i - 1])
        out_d.append(ds.iloc[i])
    return (
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        np.asarray(bases, dtype=np.float64),
        pd.Series(out_d),
    )


def _metrics(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float, float]:
    return (
        float(np.sqrt(mean_squared_error(yt, yp))),
        float(mean_absolute_error(yt, yp)),
        float(r2_score(yt, yp)),
    )


def _read_raw_csv(path: Path) -> pd.DataFrame:
    preview = pd.read_csv(path, header=None, nrows=25, dtype=str, keep_default_na=False)
    hrow = 0
    for idx, row in preview.iterrows():
        vals = {str(v).strip().lower() for v in row.tolist()}
        if "from date" in vals or "date from" in vals:
            hrow = int(idx)
            break
    return pd.read_csv(path, header=hrow, dtype=str, keep_default_na=False)


def step_raw() -> None:
    _banner(1, "Inspect Raw CPCB Worli CSV Exports (2021-2025)", str(RAW_DIR))
    files = sorted(RAW_DIR.glob("worli_*.csv"))
    print("  FILE            | ROWS | MISSING PM2.5 | PM2.5 RANGE (ug/m3) | HAS O3?")
    print("  " + "-" * 72)
    for f in files:
        df = _read_raw_csv(f)
        pm_col = next((c for c in df.columns if "pm2.5" in str(c).lower()), None)
        has_o3 = any("o3" in str(c).lower() or "ozone" in str(c).lower() for c in df.columns)
        if pm_col:
            s = df[pm_col].astype(str).str.strip()
            miss = s.str.lower().isin(MISSING_TOKENS).mean() * 100
            num = pd.to_numeric(s.mask(s.str.lower().isin(MISSING_TOKENS), np.nan), errors="coerce").dropna()
            rng = f"{num.min():5.1f} .. {num.max():6.1f}"
        else:
            miss, rng = 100.0, "n/a"
        print(f"  {f.name:<15s} | {len(df):4d} | {miss:12.1f}% | {rng:<19s} | {'Yes' if has_o3 else 'No'}")

    print("\n  Sample CPCB Metadata Header (first 6 lines of worli_2021.csv):")
    for line in (RAW_DIR / "worli_2021.csv").read_text(encoding="utf-8", errors="ignore").splitlines()[:6]:
        print("    " + line.replace(",,,,,", ""))

    # Highlight 2025 sensor anomalies
    df25 = _read_raw_csv(RAW_DIR / "worli_2025.csv")
    nh3 = pd.to_numeric(df25["NH3"], errors="coerce").dropna() if "NH3" in df25.columns else pd.Series([], dtype=float)
    nox = pd.to_numeric(df25["NOx"], errors="coerce").dropna() if "NOx" in df25.columns else pd.Series([], dtype=float)
    print("\n  Data Quality Findings in worli_2025.csv:")
    if len(nh3):
        print(f"    - NH3 (2025 summary)      : mean={nh3.mean():.2f}, std={nh3.std():.2f} (note flat ~20.9 stretch in early Jan)")
    if len(nox):
        print(f"    - NOx exact zeros         : {(nox == 0).mean()*100:.1f}% exact zeros")
    print("    - O3 (Ozone) column       : missing across all 2021-2025 exports")
    _next_cmd("python -m benchmarks.demo_worli clean")


def step_clean() -> None:
    df = pd.read_csv(DATA_DIR / "worli_daily_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    _banner(2, "Cleaned Daily Dataset & 2025 Distribution Shift", str(DATA_DIR / "worli_daily_clean.csv"))
    print(f"  Shape   : {len(df)} continuous daily rows x {len(df.columns) - 1} feature columns")
    print(f"  Span    : {df['date'].min().date()} -> {df['date'].max().date()} (NaNs remaining: {int(df.isna().sum().sum())})")
    print(f"  Columns : {', '.join(c for c in df.columns if c != 'date')}")

    print("\n  Yearly PM2.5 Summary (SPOT THE 2025 DISTRIBUTION SHIFT!):")
    print("    YEAR | DAYS |  MEAN |   STD |   MIN | MEDIAN |   MAX")
    print("    " + "-" * 54)
    for yr, grp in df.groupby(df["date"].dt.year):
        s = grp["PM2.5"]
        print(f"    {yr} | {len(grp):4d} | {s.mean():5.2f} | {s.std():5.2f} | {s.min():5.2f} | {s.median():6.2f} | {s.max():6.2f}")

    tr = df[df["date"].dt.year <= 2024]["PM2.5"]
    te = df[df["date"].dt.year == 2025]["PM2.5"]
    print(f"\n  Key insight -> Test 2025 std ({te.std():.2f}) is ~{tr.std()/te.std():.1f}x LOWER than Train 2021-2024 ({tr.std():.2f})!")
    print("  That is why RAW-target models fail under regime shift and DELTA-target wins.")
    _next_cmd("python -m benchmarks.demo_worli stl")


def step_stl() -> None:
    df, _ = _load_merged_df()
    _banner(3, "Leak-Free Causal STL Decomposition (period=365, robust=True)")
    print("  STL(PM2.5) = trend + seasonal + resid")
    print("  Fit strictly on 2021-2024 train split; projected causally onto 2025 (zero leakage).\n")

    print("  Split Summary:")
    for label, sub in (("Train 2021-2024", df[df["date"].dt.year <= 2024]), ("Test  2025     ", df[df["date"].dt.year == 2025])):
        print(
            f"    {label} | trend: {sub['trend'].min():5.1f}..{sub['trend'].max():5.1f} | "
            f"seasonal: {sub['seasonal'].min():+6.1f}..{sub['seasonal'].max():+5.1f} | "
            f"resid std: {sub['resid'].std():5.2f}"
        )

    print("\n  Sample rows around train->test boundary:")
    print("    DATE       |  PM2.5 |  TREND | SEASONAL |  RESID")
    print("    " + "-" * 48)
    boundary = df[(df["date"] >= "2024-12-29") & (df["date"] <= "2025-01-03")]
    for _, r in boundary.iterrows():
        print(f"    {r['date'].date()} | {r['PM2.5']:6.2f} | {r['trend']:6.2f} | {r['seasonal']:+8.2f} | {r['resid']:+6.2f}")
    _next_cmd("python -m benchmarks.demo_worli features")


def step_features() -> None:
    df, meta = _load_merged_df()
    train_df = df[df["date"].dt.year <= 2024].dropna().reset_index(drop=True)
    feat_cols: list[str] = meta["feature_cols"]

    _banner(4, "Pearson Feature Selection (|r| > 0.2 on Train Split Only)", f"Selected {len(feat_cols)} features x 7-day window = {len(feat_cols)*7} inputs")
    cands = [c for c in train_df.columns if c not in {"date", "PM2.5"}]
    corrs = [(c, float(train_df[c].corr(train_df["PM2.5"]))) for c in cands]
    corrs.sort(key=lambda x: abs(x[1]), reverse=True)
    print("  FEATURE      | PEARSON r | STATUS")
    print("  " + "-" * 38)
    for col, rval in corrs:
        status = "KEEP" if col in feat_cols else "drop"
        print(f"  {col:<12s} | {rval:+9.4f} | {status}")

    X3, y, b, ds = _make_windows(df, feat_cols, window=int(meta["window_size"]))
    print(f"\n  Windowed tensor shapes:")
    print(f"    Train (2021-2024) : {int((ds.dt.year <= 2024).sum())} windows x (7 days x {len(feat_cols)} features) -> 112 flat cols for XGBoost")
    print(f"    Test  (2025)      : {int((ds.dt.year == 2025).sum())} windows (untouched holdout)")
    _next_cmd("python -m benchmarks.demo_worli train_xgb")


def step_train_xgb() -> None:
    df, meta = _load_merged_df()
    feat_cols: list[str] = meta["feature_cols"]
    X3, y, base, ds = _make_windows(df, feat_cols, window=int(meta["window_size"]))
    X = X3.reshape(len(X3), -1)

    flat_names = [f"{col}_t-{7 - t}" for t in range(7) for col in feat_cols]
    tr = (ds.dt.year < 2024).to_numpy()
    va = (ds.dt.year == 2024).to_numpy()
    full = (ds.dt.year <= 2024).to_numpy()
    te = (ds.dt.year == 2025).to_numpy()

    _banner(5, "Live Training: XGBoost (RAW) vs XGBoost (DELTA) on Worli CSV", "2021-2023 train -> 2024 val (early stop) -> refit 2021-2024 -> test 2025")

    # RAW model
    raw_params = dict(learning_rate=0.03, max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=2.0, random_state=42, n_jobs=-1)
    m_raw_es = XGBRegressor(n_estimators=1500, early_stopping_rounds=50, eval_metric="rmse", **raw_params)
    m_raw_es.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    n_raw = max(20, int(m_raw_es.best_iteration) + 1)
    m_raw = XGBRegressor(n_estimators=n_raw, **raw_params)
    m_raw.fit(X[full], y[full], verbose=False)
    pred_raw = m_raw.predict(X[te])

    # DELTA model
    del_params = dict(learning_rate=0.02, max_depth=3, min_child_weight=10, subsample=0.8, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=5.0, random_state=42, n_jobs=-1)
    m_del_es = XGBRegressor(n_estimators=1500, early_stopping_rounds=50, eval_metric="rmse", **del_params)
    m_del_es.fit(X[tr], y[tr] - base[tr], eval_set=[(X[va], y[va] - base[va])], verbose=False)
    n_del = max(20, int(m_del_es.best_iteration) + 1)
    m_del = XGBRegressor(n_estimators=n_del, **del_params)
    m_del.fit(X[full], y[full] - base[full], verbose=False)
    delta_pred = m_del.predict(X[te])
    pred_del = base[te] + delta_pred

    r_naive = _metrics(y[te], base[te])
    r_raw = _metrics(y[te], pred_raw)
    r_del = _metrics(y[te], pred_del)

    print("  MODEL                     | TREES | 2025 RMSE | 2025 MAE | 2025 R2")
    print("  " + "-" * 66)
    print(f"  Naive Persistence y[t-1]  |     - | {r_naive[0]:9.4f} | {r_naive[1]:8.4f} | {r_naive[2]:7.4f}")
    print(f"  XGBoost (RAW target)      | {n_raw:5d} | {r_raw[0]:9.4f} | {r_raw[1]:8.4f} | {r_raw[2]:7.4f}")
    print(f"  XGBoost (DELTA target)    | {n_del:5d} | {r_del[0]:9.4f} | {r_del[1]:8.4f} | {r_del[2]:7.4f}")

    # Top global gain features inside delta model
    booster = m_del.get_booster()
    scores = booster.get_score(importance_type="gain")
    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:8]
    print("\n  Top 8 Most Important Features in XGBoost (DELTA) by Split Gain:")
    for rank, (fidx, gain) in enumerate(top, start=1):
        fname = flat_names[int(fidx[1:])] if fidx.startswith("f") and fidx[1:].isdigit() else fidx
        print(f"    #{rank}  {fname:<20s}  gain = {gain:8.2f}")

    print(f"\n  Delta target cut RMSE from {r_raw[0]:.2f} -> {r_del[0]:.2f} ug/m3 ({(r_raw[0]-r_del[0])/r_raw[0]*100:.1f}% drop)!")
    _next_cmd("python -m benchmarks.demo_worli predict --date 2025-11-15")


def step_predict(target_date_str: str = "2025-11-15") -> None:
    df, meta = _load_merged_df()
    feat_cols: list[str] = meta["feature_cols"]
    X3, y, base, ds = _make_windows(df, feat_cols, window=int(meta["window_size"]))
    X = X3.reshape(len(X3), -1)
    flat_names = [f"{col}_t-{7 - t}" for t in range(7) for col in feat_cols]

    matches = ds[ds.dt.strftime("%Y-%m-%d") == target_date_str]
    if matches.empty:
        raise ValueError(f"Date {target_date_str} not found in 2021-2025 windows.")
    idx = int(matches.index[0])

    _banner(6, f"Single-Day Prediction Walkthrough: {target_date_str}", "7-day past window -> XGBoost (delta) TreeSHAP vs Saved Hybrid vs Naive")

    # Show 7-day input window
    raw_idx = df.index[df["date"].dt.strftime("%Y-%m-%d") == target_date_str][0]
    win = df.iloc[raw_idx - 7 : raw_idx]
    print("  Input Window (last 7 days fed to both models):")
    print("    DATE       |  PM2.5 |   PM10 |    NO2 |    RH |   WS | SEASONAL")
    print("    " + "-" * 64)
    for _, r in win.iterrows():
        print(
            f"    {r['date'].date()} | {r['PM2.5']:6.2f} | {r['PM10']:6.2f} | {r['NO2']:6.2f} | "
            f"{r['RH']:5.1f} | {r['WS']:4.2f} | {r['seasonal']:+8.2f}"
        )

    # Fit fast XGBoost delta model on 2021-2024
    tr = (ds.dt.year < 2024).to_numpy()
    va = (ds.dt.year == 2024).to_numpy()
    full = (ds.dt.year <= 2024).to_numpy()
    del_params = dict(learning_rate=0.02, max_depth=3, min_child_weight=10, subsample=0.8, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=5.0, random_state=42, n_jobs=-1)
    m_es = XGBRegressor(n_estimators=1500, early_stopping_rounds=50, eval_metric="rmse", **del_params)
    m_es.fit(X[tr], y[tr] - base[tr], eval_set=[(X[va], y[va] - base[va])], verbose=False)
    n_del = max(20, int(m_es.best_iteration) + 1)
    m_del = XGBRegressor(n_estimators=n_del, **del_params)
    m_del.fit(X[full], y[full] - base[full], verbose=False)

    x_one = X[idx : idx + 1]
    delta_pred = float(m_del.predict(x_one)[0])
    xgb_pred = float(base[idx] + delta_pred)

    # Exact TreeSHAP explanation for this specific day
    dm = xgb.DMatrix(x_one, feature_names=flat_names)
    contribs = m_del.get_booster().predict(dm, pred_contribs=True)[0]
    top_c = sorted(zip(flat_names, contribs[:-1]), key=lambda x: abs(x[1]), reverse=True)[:5]
    print(f"\n  XGBoost (delta) TreeSHAP for {target_date_str} (base bias={contribs[-1]:+.3f}):")
    for fname, cval in top_c:
        print(f"    {fname:<20s} : {cval:+7.3f} ug/m3")
    print(f"  => Predicted delta = {delta_pred:+.2f} ug/m3  |  Anchor y[t-1] = {base[idx]:.2f}  =>  {xgb_pred:.2f} ug/m3")

    # Compare vs Saved Keras Hybrid (v1)
    from benchmarks.restore_v1 import AttentionLayer
    import keras

    x_scaler = joblib.load(ARTIFACTS_DIR / "x_scaler.joblib")
    y_scaler = joblib.load(ARTIFACTS_DIR / "y_scaler.joblib")
    kmodel = keras.models.load_model(ARTIFACTS_DIR / "model.keras", custom_objects={"AttentionLayer": AttentionLayer}, compile=False)
    x_s = x_scaler.transform(X3[idx]).reshape(1, 7, len(feat_cols)).astype(np.float32)
    hyb_pred = float(y_scaler.inverse_transform(kmodel.predict(x_s, verbose=0).reshape(-1, 1))[0, 0])

    actual = float(y[idx])
    naive = float(base[idx])
    print(f"\n  Head-to-Head on {target_date_str} (Actual PM2.5 = {actual:.2f} ug/m3):")
    print(f"    Naive Persistence       : {naive:6.2f} ug/m3  (abs err = {abs(naive - actual):.2f})")
    print(f"    XGBoost (delta)         : {xgb_pred:6.2f} ug/m3  (abs err = {abs(xgb_pred - actual):.2f})")
    print(f"    Saved Hybrid v1 (raw)   : {hyb_pred:6.2f} ug/m3  (abs err = {abs(hyb_pred - actual):.2f})")
    _next_cmd("python -m benchmarks.demo_worli compare")


def step_compare() -> None:
    _banner(7, "Complete Worli 2021-2025 Benchmark Tables")

    fair_csv = PLOTS_DIR / "fair_2x2_showdown.csv"
    print("  [A] Fair 2x2 Showdown (2021-2023 train -> 2024 val -> 2025 UNTOUCHED test):")
    print("    MODEL                                    | 2024 VAL | 2025 RMSE | 2025 MAE | 2025 R2")
    print("    " + "-" * 84)
    with fair_csv.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            print(
                f"    {r['model']:<40s} | {(r['val_2024_rmse'] or '-'):>8s} | "
                f"{r['test_all_rmse']:>9s} | {r['test_all_mae']:>8s} | {r['test_all_r2']:>7s}"
            )

    mh_csv = PLOTS_DIR / "xgboost_multihorizon_7day.csv"
    if mh_csv.is_file():
        print("\n  [B] Direct 7-Day Multi-Horizon Check (XGBoost delta on Worli 2025):")
        print("    HORIZON | TREES | XGB RMSE | NAIVE RMSE | XGB R2 | BEATS NAIVE?")
        print("    " + "-" * 64)
        with mh_csv.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                print(
                    f"    {r['horizon']:<7s} | {r['n_trees']:>5s} | {r['xgb_rmse']:>8s} | "
                    f"{r['naive_rmse']:>10s} | {r['xgb_r2']:>6s} | {r['beats_naive']}"
                )

    print("\n  Key Takeaway: Removing 2025 early-stopping optimism exposed the raw hybrid")
    print("  (5.95 -> 8.34 RMSE). With delta targets, XGBoost wins untouched 2025 (4.21 vs 4.84).\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.demo_worli",
        description="Step-by-step terminal walkthrough of the Worli CPCB 2021-2025 dataset.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("raw", help="Step 1: Raw CPCB Worli 2021-2025 CSV inspection")
    sub.add_parser("clean", help="Step 2: Cleaned CSV + 2025 variance shift")
    sub.add_parser("stl", help="Step 3: Leak-free causal STL decomposition")
    sub.add_parser("features", help="Step 4: Pearson selection + 7x16 window tensor")
    sub.add_parser("train_xgb", help="Step 5: Train XGBoost raw vs delta live + gain importance")
    p6 = sub.add_parser("predict", help="Step 6: Walk through one real 2025 test day prediction")
    p6.add_argument("--date", default="2025-11-15", help="Target date in YYYY-MM-DD (default: 2025-11-15)")
    sub.add_parser("compare", help="Step 7: Full fair 2x2 & 7-day multi-horizon tables")

    args = parser.parse_args()
    if args.cmd == "raw":
        step_raw()
    elif args.cmd == "clean":
        step_clean()
    elif args.cmd == "stl":
        step_stl()
    elif args.cmd == "features":
        step_features()
    elif args.cmd == "train_xgb":
        step_train_xgb()
    elif args.cmd == "predict":
        step_predict(target_date_str=args.date)
    elif args.cmd == "compare":
        step_compare()


if __name__ == "__main__":
    main()
