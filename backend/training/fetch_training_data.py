"""Fetch continuous historical daily AQ + weather data for Mumbai from Open-Meteo.

Pulls hourly records from:
  - Air Quality archive: https://air-quality-api.open-meteo.com/v1/air-quality
  - Historical weather : https://archive-api.open-meteo.com/v1/archive

Aggregates to daily means in Asia/Kolkata (using circular mean for wind direction and
also saving `o3_max8h` daily max 8-hour rolling mean for CPCB NAQI reference).

Usage:
    python -m backend.training.fetch_training_data
    python -m backend.training.fetch_training_data --start-date 2022-08-05 --end-date 2025-12-31
"""

from __future__ import annotations

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from backend.config import (
    DATA_DIR,
    OPEN_METEO_AQ_URL,
    OPEN_METEO_ARCHIVE_WEATHER_URL,
    TIMEZONE,
    TRAINING_ZONES,
)

AQ_HOURLY_VARS = "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,ozone"
WX_HOURLY_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure"


def _circular_mean_deg(series: pd.Series) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if vals.size == 0:
        return float("nan")
    rad = np.deg2rad(vals % 360.0)
    mean_rad = np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))
    return float(np.rad2deg(mean_rad) % 360.0)


def _fetch_json_with_retry(client: httpx.Client, url: str, params: dict, retries: int = 3) -> dict:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_exc = exc
            wait = 2.0 * attempt
            print(f"  Retry {attempt}/{retries} after error ({exc}); waiting {wait:.0f}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed fetching {url} after {retries} attempts: {last_exc}")


def _aggregate_aq_hourly(payload: dict) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(hourly["time"]),
            "pm2_5": pd.to_numeric(hourly["pm2_5"], errors="coerce"),
            "pm10": pd.to_numeric(hourly["pm10"], errors="coerce"),
            "no2": pd.to_numeric(hourly["nitrogen_dioxide"], errors="coerce"),
            "so2": pd.to_numeric(hourly["sulphur_dioxide"], errors="coerce"),
            "o3": pd.to_numeric(hourly["ozone"], errors="coerce"),
        }
    )
    df = df.sort_values("time").reset_index(drop=True)
    df["o3_8h"] = df["o3"].rolling(8, min_periods=4).mean()
    df["date"] = df["time"].dt.normalize()
    daily = (
        df.groupby("date", as_index=False)
        .agg(
            pm2_5=("pm2_5", "mean"),
            pm10=("pm10", "mean"),
            no2=("no2", "mean"),
            so2=("so2", "mean"),
            o3=("o3", "mean"),
            o3_max8h=("o3_8h", "max"),
        )
    )
    return daily


def _aggregate_wx_hourly(payload: dict) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(hourly["time"]),
            "at": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
            "rh": pd.to_numeric(hourly["relative_humidity_2m"], errors="coerce"),
            "ws": pd.to_numeric(hourly["wind_speed_10m"], errors="coerce"),
            "wd": pd.to_numeric(hourly["wind_direction_10m"], errors="coerce"),
            "bp": pd.to_numeric(hourly["surface_pressure"], errors="coerce"),
        }
    )
    df["date"] = df["time"].dt.normalize()
    daily = (
        df.groupby("date", as_index=False)
        .agg(
            at=("at", "mean"),
            rh=("rh", "mean"),
            ws=("ws", "mean"),
            wd=("wd", _circular_mean_deg),
            bp=("bp", "mean"),
        )
    )
    return daily


def fetch_all_zones(start_date: str, end_date: str, out_path: Path, reuse_path: Path | None = None) -> Path:
    frames: list[pd.DataFrame] = []
    cached_by_zone: dict[str, pd.DataFrame] = {}
    if reuse_path is not None and reuse_path.is_file():
        old_df = pd.read_csv(reuse_path)
        old_df["date"] = pd.to_datetime(old_df["date"])
        for zid, grp in old_df.groupby("zone"):
            cached_by_zone[str(zid)] = grp.copy()
        print(f"Loaded cached data for {len(cached_by_zone)} zone(s) from {reuse_path}.", flush=True)

    with httpx.Client(timeout=60.0) as client:
        for zone in TRAINING_ZONES:
            zid = str(zone["id"])
            if zid in cached_by_zone:
                print(f"Reusing cached '{zid}' ({len(cached_by_zone[zid])} rows).", flush=True)
                frames.append(cached_by_zone[zid])
                continue
            lat = float(zone["latitude"])
            lon = float(zone["longitude"])
            print(f"Fetching '{zid}' ({lat}, {lon}) from {start_date} to {end_date}...", flush=True)

            aq_json = _fetch_json_with_retry(
                client,
                OPEN_METEO_AQ_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": start_date,
                    "end_date": end_date,
                    "hourly": AQ_HOURLY_VARS,
                    "timezone": TIMEZONE,
                },
            )
            time.sleep(0.5)

            wx_json = _fetch_json_with_retry(
                client,
                OPEN_METEO_ARCHIVE_WEATHER_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": start_date,
                    "end_date": end_date,
                    "hourly": WX_HOURLY_VARS,
                    "timezone": TIMEZONE,
                    "wind_speed_unit": "ms",
                },
            )
            time.sleep(0.5)

            aq_daily = _aggregate_aq_hourly(aq_json)
            wx_daily = _aggregate_wx_hourly(wx_json)
            merged = aq_daily.merge(wx_daily, on="date", how="inner")
            merged["zone"] = zid
            merged["lat"] = lat
            merged["lon"] = lon

            # Interpolate any rare short gaps (1-2 days) inside a single zone strictly chronologically.
            num_cols = ["pm2_5", "pm10", "no2", "so2", "o3", "o3_max8h", "at", "rh", "ws", "bp"]
            missing_before = int(merged[num_cols].isna().sum().sum())
            merged = merged.sort_values("date").reset_index(drop=True)
            merged[num_cols] = merged[num_cols].interpolate(method="linear", limit=3)
            merged["wd"] = merged["wd"].ffill().bfill()
            # Drop leading/trailing rows where all 5 target pollutants are missing.
            merged = merged.dropna(subset=["pm2_5", "pm10", "no2", "so2", "o3"], how="all")
            print(
                f"  -> {len(merged)} daily rows | missing cells before interp: {missing_before} | "
                f"span: {merged['date'].min().date()} to {merged['date'].max().date()}",
                flush=True,
            )
            frames.append(merged)

    full = pd.concat(frames, ignore_index=True)
    col_order = [
        "date",
        "zone",
        "lat",
        "lon",
        "pm2_5",
        "pm10",
        "no2",
        "so2",
        "o3",
        "o3_max8h",
        "at",
        "rh",
        "ws",
        "wd",
        "bp",
    ]
    full = full[col_order].sort_values(["zone", "date"]).reset_index(drop=True)
    full["date"] = full["date"].dt.strftime("%Y-%m-%d")
    for c in ["pm2_5", "pm10", "no2", "so2", "o3", "o3_max8h", "at", "rh", "ws", "wd", "bp"]:
        full[c] = full[c].round(4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(out_path, index=False)
    print(f"\nSaved {len(full)} total daily rows across {len(TRAINING_ZONES)} zones -> {out_path}", flush=True)
    return out_path


def main() -> None:
    default_end = (date.today() - timedelta(days=5)).isoformat()
    parser = argparse.ArgumentParser(description="Fetch Open-Meteo AQ + weather archive for India training zones.")
    parser.add_argument("--start-date", default="2022-08-05", help="YYYY-MM-DD (CAMS archive starts ~Aug 2022)")
    parser.add_argument("--end-date", default=default_end, help=f"YYYY-MM-DD (default: {default_end})")
    parser.add_argument(
        "--out",
        default=str(DATA_DIR / "india_daily_openmeteo.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--reuse",
        default=str(DATA_DIR / "mumbai_daily_openmeteo.csv"),
        help="Optional existing CSV to reuse already-fetched zones from",
    )
    args = parser.parse_args()
    reuse = Path(args.reuse) if args.reuse else None
    fetch_all_zones(start_date=args.start_date, end_date=args.end_date, out_path=Path(args.out), reuse_path=reuse)


if __name__ == "__main__":
    main()
