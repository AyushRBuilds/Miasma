"""Train 35 pooled multi-zone direct-horizon XGBoost (delta) models.

5 pollutants (pm2_5, pm10, no2, so2, o3) x 7 horizons (t+1 .. t+7).

Strict holdout discipline (zero test peeking):
  - Chronological split by origin date across all zones:
      * test  : last `test_days` days (default 180)
      * val   : `val_days` days immediately before test (default 180) — early stopping ONLY
      * train : all earlier dates
  - After finding best n_estimators on train -> val, each model is refit on
    train + val and evaluated ONCE on the untouched test split vs Naive Persistence.

Usage:
    python -m backend.training.train_xgboost
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from backend.config import DATA_DIR, HORIZONS, MODELS_DIR, POLLUTANTS
from backend.services.features import build_training_table, get_feature_columns

SEED = 42

XGB_PARAMS: dict[str, object] = {
    "learning_rate": 0.03,
    "max_depth": 4,
    "min_child_weight": 15,
    "subsample": 0.8,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.5,
    "reg_lambda": 5.0,
    "tree_method": "hist",
}


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def train_all(
    data_path: Path,
    models_dir: Path,
    val_days: int = 180,
    test_days: int = 180,
    max_depth: int = 4,
    min_child_weight: int = 15,
    n_estimators: int = 1500,
    device: str = "cpu",
    eval_zones: list[str] | None = None,
    compare_meta_path: Path | None = None,
) -> dict:
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Training CSV not found: {data_path}. Run `python -m backend.training.fetch_training_data` first."
        )

    xgb_params = dict(XGB_PARAMS)
    xgb_params["max_depth"] = max_depth
    xgb_params["min_child_weight"] = min_child_weight
    xgb_params["device"] = device

    prev_meta: dict | None = None
    if compare_meta_path is not None and compare_meta_path.is_file():
        prev_meta = json.loads(compare_meta_path.read_text(encoding="utf-8"))

    df_raw = pd.read_csv(data_path)
    df_raw["date"] = pd.to_datetime(df_raw["date"])
    df_raw = df_raw.sort_values(["zone", "date"]).reset_index(drop=True)

    max_date = df_raw["date"].max()
    test_start = max_date - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)

    print(
        f"Loaded {len(df_raw):,} rows across {df_raw['zone'].nunique()} zone(s): "
        f"{df_raw['date'].min().date()} to {max_date.date()}\n"
        f"Params -> max_depth={max_depth}, min_child_weight={min_child_weight}, n_estimators={n_estimators}, device={device}\n"
        f"Split boundaries -> train: < {val_start.date()} | val: {val_start.date()}..{(test_start - pd.Timedelta(days=1)).date()} "
        f"| test: >= {test_start.date()}\n",
        flush=True,
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    meta_models: dict[str, dict[str, dict]] = {p: {} for p in POLLUTANTS}
    summary_rows: list[dict] = []
    subset_wins = 0
    subset_total = 0
    vs_prev_wins = 0
    vs_prev_total = 0

    for pollutant in POLLUTANTS:
        feature_cols = get_feature_columns(pollutant)
        for h in HORIZONS:
            table = build_training_table(df_raw, pollutant, h)
            # Split strictly by target_date so future targets never overlap test!
            tr = table[table["target_date"] < val_start]
            va = table[(table["target_date"] >= val_start) & (table["target_date"] < test_start)]
            te = table[table["target_date"] >= test_start]
            full = table[table["target_date"] < test_start]

            if len(tr) < 100 or len(va) < 30 or len(te) < 30:
                raise ValueError(
                    f"Insufficient rows for {pollutant} h={h}: train={len(tr)}, val={len(va)}, test={len(te)}"
                )

            X_tr, y_tr = tr[feature_cols].to_numpy(dtype=np.float32), tr["delta"].to_numpy(dtype=np.float32)
            X_va, y_va = va[feature_cols].to_numpy(dtype=np.float32), va["delta"].to_numpy(dtype=np.float32)
            X_full, y_full = full[feature_cols].to_numpy(dtype=np.float32), full["delta"].to_numpy(dtype=np.float32)
            X_te = te[feature_cols].to_numpy(dtype=np.float32)

            es_model = XGBRegressor(
                n_estimators=n_estimators,
                early_stopping_rounds=50,
                eval_metric="rmse",
                random_state=SEED,
                n_jobs=-1,
                **xgb_params,
            )
            es_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            best_n = max(20, int(es_model.best_iteration) + 1)

            final_model = XGBRegressor(
                n_estimators=best_n,
                random_state=SEED,
                n_jobs=-1,
                **xgb_params,
            )
            final_model.fit(X_full, y_full, verbose=False)

            delta_pred = final_model.predict(X_te).astype(np.float64)
            y_base = te["base"].to_numpy(dtype=np.float64)
            y_true = te["y_true"].to_numpy(dtype=np.float64)
            y_pred = np.maximum(0.0, y_base + delta_pred)

            m_xgb = _metrics(y_true, y_pred)
            m_naive = _metrics(y_true, y_base)
            beats = m_xgb["rmse"] < m_naive["rmse"]

            artifact_name = f"{pollutant}_h{h}.joblib"
            joblib.dump(final_model, models_dir / artifact_name)

            entry: dict = {
                "artifact": artifact_name,
                "n_trees": best_n,
                "train_samples": int(len(full)),
                "test_samples": int(len(te)),
                "metrics": m_xgb,
                "naive_persistence": m_naive,
                "beats_naive": beats,
            }

            extra_msg = ""
            if eval_zones:
                mask = te["zone"].isin(eval_zones).to_numpy()
                if mask.any():
                    sub_xgb = _metrics(y_true[mask], y_pred[mask])
                    sub_naive = _metrics(y_true[mask], y_base[mask])
                    sub_beats = sub_xgb["rmse"] < sub_naive["rmse"]
                    entry["eval_subset_metrics"] = sub_xgb
                    entry["eval_subset_naive"] = sub_naive
                    subset_total += 1
                    if sub_beats:
                        subset_wins += 1
                    extra_msg = f" | sub={sub_xgb['rmse']:6.3f} (R2={sub_xgb['r2']:+.3f})"
                    if prev_meta:
                        prev_rmse = (
                            prev_meta.get("models", {})
                            .get(pollutant, {})
                            .get(str(h), {})
                            .get("metrics", {})
                            .get("rmse")
                        )
                        if prev_rmse is not None:
                            vs_prev_total += 1
                            if sub_xgb["rmse"] < float(prev_rmse):
                                vs_prev_wins += 1
                            delta_r = sub_xgb["rmse"] - float(prev_rmse)
                            extra_msg += f" vs prev={prev_rmse:6.3f} ({delta_r:+.3f})"

            meta_models[pollutant][str(h)] = entry
            summary_rows.append(
                {
                    "pollutant": pollutant,
                    "h": f"t+{h}",
                    "trees": best_n,
                    "xgb_rmse": m_xgb["rmse"],
                    "naive_rmse": m_naive["rmse"],
                    "xgb_r2": m_xgb["r2"],
                    "naive_r2": m_naive["r2"],
                    "beats_naive": beats,
                }
            )
            print(
                f"  {pollutant:<6s} t+{h} | trees={best_n:4d} | "
                f"RMSE={m_xgb['rmse']:6.3f} vs Naive={m_naive['rmse']:6.3f} | "
                f"R2={m_xgb['r2']:+.3f} vs {m_naive['r2']:+.3f} [{'WIN' if beats else 'TIE/LOSS'}]{extra_msg}",
                flush=True,
            )

    summary_df = pd.DataFrame(summary_rows)
    wins = int(summary_df["beats_naive"].sum())
    print(f"\nSaved 35 XGBoost (delta) models -> {models_dir} | Beats Naive on {wins}/35 pollutant-horizons.", flush=True)
    if subset_total:
        print(f"Eval subset (India-12) beats Naive: {subset_wins}/{subset_total}", flush=True)
    if vs_prev_total:
        print(f"Eval subset beats previous 12-city models: {vs_prev_wins}/{vs_prev_total}", flush=True)

    meta = {
        "architecture": "XGBoost-Direct-Delta",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": "Open-Meteo Air Quality (CAMS) + Historical Weather Archive",
        "date_range": {
            "start": str(df_raw["date"].min().date()),
            "end": str(max_date.date()),
            "val_start": str(val_start.date()),
            "test_start": str(test_start.date()),
        },
        "zones": sorted(df_raw["zone"].unique().tolist()),
        "zone_count": int(df_raw["zone"].nunique()),
        "pollutants": list(POLLUTANTS),
        "horizons": list(HORIZONS),
        "feature_cols": {p: get_feature_columns(p) for p in POLLUTANTS},
        "hyperparameters": xgb_params,
        "wins_vs_naive": f"{wins}/{len(summary_rows)}",
        "eval_subset_wins_vs_prev": f"{vs_prev_wins}/{vs_prev_total}" if vs_prev_total else None,
        "models": meta_models,
    }
    meta_path = models_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {meta_path}", flush=True)
    return meta


def main() -> None:
    from backend.config import TRAINING_ZONES

    parser = argparse.ArgumentParser(description="Train 35 pooled multi-city XGBoost (delta) models.")
    parser.add_argument("--data", default=str(DATA_DIR / "india_daily_openmeteo.csv"))
    parser.add_argument("--models-dir", default=str(MODELS_DIR))
    parser.add_argument("--val-days", type=int, default=180)
    parser.add_argument("--test-days", type=int, default=180)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-child-weight", type=int, default=15)
    parser.add_argument("--n-estimators", type=int, default=1500)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-india12", action="store_true", help="Report apples-to-apples RMSE on original 12 India zones")
    parser.add_argument("--compare-meta", default=None, help="Optional previous meta.json to compare RMSE against")
    args = parser.parse_args()
    eval_zones = [str(z["id"]) for z in TRAINING_ZONES] if args.eval_india12 else None
    cmp_path = Path(args.compare_meta) if args.compare_meta else None
    train_all(
        Path(args.data),
        Path(args.models_dir),
        val_days=args.val_days,
        test_days=args.test_days,
        max_depth=args.max_depth,
        min_child_weight=args.min_child_weight,
        n_estimators=args.n_estimators,
        device=args.device,
        eval_zones=eval_zones,
        compare_meta_path=cmp_path,
    )


if __name__ == "__main__":
    main()
