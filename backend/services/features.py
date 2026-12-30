"""Shared feature-engineering contract used identically by training and live serving.

Single source of truth guarantees zero train/serve feature drift or ordering bugs.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Mapping

import numpy as np
import pandas as pd

from backend.config import POLLUTANTS

WEATHER_COLS: tuple[str, ...] = ("at", "rh", "ws", "wd", "bp")


def get_feature_columns(target_pollutant: str) -> list[str]:
    """Return canonical ordered feature names for `(target_pollutant, horizon)`."""
    if target_pollutant not in POLLUTANTS:
        raise ValueError(f"Unknown pollutant: {target_pollutant!r}")

    other_pollutants = [p for p in POLLUTANTS if p != target_pollutant]
    cols = [f"{target_pollutant}_lag{lag}" for lag in range(7)]
    cols += [
        f"{target_pollutant}_roll_mean_3",
        f"{target_pollutant}_roll_std_3",
        f"{target_pollutant}_roll_mean_7",
        f"{target_pollutant}_roll_std_7",
        f"{target_pollutant}_diff_0_1",
    ]
    cols += [f"{other}_lag0" for other in other_pollutants]
    cols += [
        "at_0",
        "rh_0",
        "ws_0",
        "wd_sin_0",
        "wd_cos_0",
        "bp_0",
        "at_fut",
        "rh_fut",
        "ws_fut",
        "wd_sin_fut",
        "wd_cos_fut",
        "bp_fut",
        "at_delta",
        "rh_delta",
        "ws_delta",
        "bp_delta",
        "doy_sin",
        "doy_cos",
        "dow_sin",
        "dow_cos",
        "month",
        "lat",
        "lon",
    ]
    return cols


def _angle_sincos(deg: float) -> tuple[float, float]:
    if not np.isfinite(deg):
        return float("nan"), float("nan")
    rad = math.radians(float(deg) % 360.0)
    return math.sin(rad), math.cos(rad)


def build_training_table(df_all: pd.DataFrame, target_pollutant: str, horizon: int) -> pd.DataFrame:
    """Build strictly causal training dataframe for one `(target_pollutant, horizon)`.

    Every group (`zone`) is shifted independently so lags never cross zone boundaries.
    Target column is `delta = y(t+h) - y(t)`, with `base = y(t)` and `y_true = y(t+h)`.
    """
    frames: list[pd.DataFrame] = []
    other_pollutants = [p for p in POLLUTANTS if p != target_pollutant]

    for _, g in df_all.groupby("zone", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        out = pd.DataFrame(
            {
                "date": g["date"],
                "target_date": g["date"].shift(-horizon),
                "zone": g["zone"],
                "lat": g["lat"].astype(float),
                "lon": g["lon"].astype(float),
                "base": g[target_pollutant].astype(float),
                "y_true": g[target_pollutant].shift(-horizon).astype(float),
            }
        )
        out["delta"] = out["y_true"] - out["base"]

        target_series = g[target_pollutant].astype(float)
        for lag in range(7):
            out[f"{target_pollutant}_lag{lag}"] = target_series.shift(lag)

        out[f"{target_pollutant}_roll_mean_3"] = target_series.rolling(3, min_periods=2).mean()
        out[f"{target_pollutant}_roll_std_3"] = target_series.rolling(3, min_periods=2).std().fillna(0.0)
        out[f"{target_pollutant}_roll_mean_7"] = target_series.rolling(7, min_periods=3).mean()
        out[f"{target_pollutant}_roll_std_7"] = target_series.rolling(7, min_periods=3).std().fillna(0.0)
        out[f"{target_pollutant}_diff_0_1"] = out[f"{target_pollutant}_lag0"] - out[f"{target_pollutant}_lag1"]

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
    feature_cols = get_feature_columns(target_pollutant)
    combined = combined.dropna(subset=["target_date", "base", "y_true", "delta"] + [f"{target_pollutant}_lag0"])
    # XGBoost handles any remaining sparse NaNs natively; keep rows where core target & weather exist.
    combined = combined.sort_values(["date", "zone"]).reset_index(drop=True)
    return combined[["date", "target_date", "zone", "base", "y_true", "delta"] + feature_cols]


def build_inference_row(
    target_pollutant: str,
    recent_aq_by_lag: Mapping[str, list[float]],
    origin_weather: Mapping[str, float],
    future_weather: Mapping[str, float],
    target_date: date,
    lat: float,
    lon: float,
) -> dict[str, float]:
    """Construct a single feature dictionary matching `get_feature_columns(target_pollutant)`.

    `recent_aq_by_lag[pollutant]` must be ordered `[lag0 (today), lag1, ..., lag6]`.
    """
    seq = [float(v) for v in recent_aq_by_lag[target_pollutant]]
    if len(seq) < 7:
        pad_val = seq[-1] if seq else float("nan")
        seq = seq + [pad_val] * (7 - len(seq))
    seq = seq[:7]

    row: dict[str, float] = {}
    for lag in range(7):
        row[f"{target_pollutant}_lag{lag}"] = seq[lag]

    s3 = np.asarray(seq[:3], dtype=np.float64)
    s7 = np.asarray(seq[:7], dtype=np.float64)
    row[f"{target_pollutant}_roll_mean_3"] = float(np.nanmean(s3)) if np.any(np.isfinite(s3)) else float("nan")
    row[f"{target_pollutant}_roll_std_3"] = float(np.nanstd(s3, ddof=1)) if np.sum(np.isfinite(s3)) >= 2 else 0.0
    row[f"{target_pollutant}_roll_mean_7"] = float(np.nanmean(s7)) if np.any(np.isfinite(s7)) else float("nan")
    row[f"{target_pollutant}_roll_std_7"] = float(np.nanstd(s7, ddof=1)) if np.sum(np.isfinite(s7)) >= 2 else 0.0
    row[f"{target_pollutant}_diff_0_1"] = seq[0] - seq[1]

    for other in POLLUTANTS:
        if other == target_pollutant:
            continue
        other_seq = recent_aq_by_lag.get(other, [])
        row[f"{other}_lag0"] = float(other_seq[0]) if other_seq else float("nan")

    at0 = float(origin_weather.get("at", float("nan")))
    rh0 = float(origin_weather.get("rh", float("nan")))
    ws0 = float(origin_weather.get("ws", float("nan")))
    wd0 = float(origin_weather.get("wd", float("nan")))
    bp0 = float(origin_weather.get("bp", float("nan")))
    wd_sin_0, wd_cos_0 = _angle_sincos(wd0)

    at_f = float(future_weather.get("at", at0))
    rh_f = float(future_weather.get("rh", rh0))
    ws_f = float(future_weather.get("ws", ws0))
    wd_f = float(future_weather.get("wd", wd0))
    bp_f = float(future_weather.get("bp", bp0))
    wd_sin_f, wd_cos_f = _angle_sincos(wd_f)

    row.update(
        {
            "at_0": at0,
            "rh_0": rh0,
            "ws_0": ws0,
            "wd_sin_0": wd_sin_0,
            "wd_cos_0": wd_cos_0,
            "bp_0": bp0,
            "at_fut": at_f,
            "rh_fut": rh_f,
            "ws_fut": ws_f,
            "wd_sin_fut": wd_sin_f,
            "wd_cos_fut": wd_cos_f,
            "bp_fut": bp_f,
            "at_delta": at_f - at0,
            "rh_delta": rh_f - rh0,
            "ws_delta": ws_f - ws0,
            "bp_delta": bp_f - bp0,
            "doy_sin": math.sin(2.0 * math.pi * target_date.timetuple().tm_yday / 365.25),
            "doy_cos": math.cos(2.0 * math.pi * target_date.timetuple().tm_yday / 365.25),
            "dow_sin": math.sin(2.0 * math.pi * target_date.weekday() / 7.0),
            "dow_cos": math.cos(2.0 * math.pi * target_date.weekday() / 7.0),
            "month": float(target_date.month),
            "lat": float(lat),
            "lon": float(lon),
        }
    )
    return row
