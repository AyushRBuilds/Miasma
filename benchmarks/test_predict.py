"""Quick live test script for the Mumbai PM2.5 FastAPI backend (main.py).

Builds a real 7-day feature payload from the last days of `data/worli_daily_clean.csv`
and `data/worli_stl_fast_cache.csv` (aligned to `artifacts/worli/meta.json["feature_cols"]`),
then calls:
  - GET  http://127.0.0.1:8000/
  - GET  http://127.0.0.1:8000/stations
  - POST http://127.0.0.1:8000/predict

Run `uvicorn main:app --reload` in another terminal first, then:
  python test_predict.py
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
TARGET_COL = "PM2.5"
MAX_LAG = 7


def _http_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _target_slug(target_col: str) -> str:
    return target_col.strip().lower().replace(".", "").replace(" ", "_")


def build_payload(artifact_id: str = "worli", days_from_end: int = 1) -> tuple[dict, str, str, float, str]:
    """Build a valid POST /predict payload using real historical rows."""
    meta = json.loads((ARTIFACTS_DIR / artifact_id / "meta.json").read_text(encoding="utf-8"))
    station = str(meta.get("station", artifact_id))
    target_col = str(meta.get("target", TARGET_COL))
    feature_cols: list[str] = meta["feature_cols"]
    stl_mode = meta.get("stl_mode", "fast")
    is_default = target_col.strip().upper() == "PM2.5"

    df = pd.read_csv(DATA_DIR / f"{station}_daily_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    cache_prefix = station if is_default else f"{station}_{_target_slug(target_col)}"
    stl_df = pd.read_csv(DATA_DIR / f"{cache_prefix}_stl_{stl_mode}_cache.csv")[["trend", "seasonal", "resid"]]
    df = pd.concat([df, stl_df], axis=1)

    for lag in range(1, MAX_LAG + 1):
        df[f"{target_col}_lag{lag}"] = df[target_col].shift(lag)
    df = df.dropna().reset_index(drop=True)

    # Pick a target day near the end of the dataset so we can compare against actual value.
    target_idx = len(df) - days_from_end
    if target_idx < 7:
        raise ValueError("Not enough rows to build a 7-day input window.")

    window_df = df.iloc[target_idx - 7 : target_idx]
    target_row = df.iloc[target_idx]

    last_7_days = [
        {col: round(float(row[col]), 4) for col in feature_cols}
        for _, row in window_df.iterrows()
    ]
    payload = {"station": artifact_id, "last_7_days": last_7_days}
    window_span = f"{window_df['date'].min().date()} to {window_df['date'].max().date()}"
    target_date = str(target_row["date"].date())
    actual_val = float(target_row[target_col])
    return payload, target_col, window_span, actual_val, target_date


def main() -> None:
    parser = argparse.ArgumentParser(description="Test FastAPI /predict endpoint with real data.")
    parser.add_argument(
        "--station",
        default="worli",
        help="Artifact ID under artifacts/ (e.g. worli, worli_pm10, worli_no2, or 'all'; default: worli)",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="API base URL")
    parser.add_argument(
        "--days-from-end",
        type=int,
        default=1,
        help="Target day offset from end of dataset (1 = last day in CSV, e.g. 2025-12-30)",
    )
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    try:
        print("1) GET /")
        health = _http_json(f"{base}/")
        print("  ", json.dumps(health, indent=2))

        print("\n2) GET /stations")
        stations_resp = _http_json(f"{base}/stations")
        print("  ", json.dumps(stations_resp, indent=2))

        req_station = args.station.strip().lower()
        targets = health.get("loaded_stations", []) if req_station == "all" else [req_station]

        for artifact_id in targets:
            payload, target_col, window_span, actual_val, target_date = build_payload(
                artifact_id=artifact_id,
                days_from_end=args.days_from_end,
            )
            print(
                f"\n3) POST /predict [{artifact_id} | {target_col}] "
                f"(window: {window_span} -> predicting {target_date})"
            )
            result = _http_json(f"{base}/predict", payload=payload)
            print("  ", json.dumps(result, indent=2))

            pred = float(result.get("predicted_value", result["predicted_pm25_ug_m3"]))
            err = abs(pred - actual_val)
            print(f"Comparison vs actual {target_col} on {target_date}:")
            print(f"  Predicted : {pred:.2f} µg/m³")
            print(f"  Actual    : {actual_val:.2f} µg/m³")
            print(f"  Abs Error : {err:.2f} µg/m³")
    except urllib.error.URLError as exc:
        print(f"\nCould not reach {base}: {exc}")
        print("Start the server first in another terminal:\n  uvicorn main:app --reload")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"\nHTTP {exc.code} error: {body}")


if __name__ == "__main__":
    main()
