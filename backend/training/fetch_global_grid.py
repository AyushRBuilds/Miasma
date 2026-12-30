"""Build a deduplicated ~40 km global grid from live CPCB + WAQI stations and fetch 4+ years
of aligned daily AQ + weather history from Open-Meteo with batching and per-zone checkpoints.

Option A design:
  - Preserves all 12 original India `TRAINING_ZONES` verbatim (reused from `india_daily_openmeteo.csv`).
  - Snaps live official CPCB India stations (~350-559) + WAQI 9-region global sweep (~3,100+)
    onto `0.4° x 0.4°` (~44 km) cells so we never waste API calls duplicating the same CAMS cell.
  - Selects balanced geographic coverage across India (`--max-india`) and all 9 world regions
    (`--max-global`, round-robin across continents).
  - Uses multi-coordinate Open-Meteo batching (`AQ` hourly -> daily mean + `WX` daily mean) with
    per-zone CSV checkpointing under `backend/data/global_grid_cache/` so runs resume cleanly.

Usage:
    python -m backend.training.fetch_global_grid --end-date 2026-12-20
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from backend.config import (
    DATA_DIR,
    OPEN_METEO_AQ_URL,
    OPEN_METEO_ARCHIVE_WEATHER_URL,
    TIMEZONE,
    TRAINING_ZONES,
    WORLD_REGION_BOUNDS,
)
from backend.services.cpcb_datagov import CPCBDataGovClient
from backend.services.waqi import WAQIClient

AQ_HOURLY_VARS = "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,ozone"
WX_DAILY_VARS = (
    "temperature_2m_mean,relative_humidity_2m_mean,"
    "wind_speed_10m_mean,wind_direction_10m_dominant,surface_pressure_mean"
)

CACHE_DIR = DATA_DIR / "global_grid_cache"
MANIFEST_PATH = DATA_DIR / "global_grid_zones.json"
DEFAULT_OUT_PATH = DATA_DIR / "global_daily_openmeteo.csv"
INDIA_BASE_CSV = DATA_DIR / "india_daily_openmeteo.csv"


def _slugify(raw: str, lat: float, lon: float) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")[:28]
    if not clean:
        clean = "cell"
    ns = "n" if lat >= 0 else "s"
    ew = "e" if lon >= 0 else "w"
    return f"{clean}_{ns}{abs(lat):.1f}_{ew}{abs(lon):.1f}".replace(".", "p")


def _cell_key(lat: float, lon: float, step_deg: float = 0.4) -> tuple[int, int]:
    return (int(round(lat / step_deg)), int(round(lon / step_deg)))


def _region_index(lat: float, lon: float) -> int:
    for idx, (lat_min, lon_min, lat_max, lon_max) in enumerate(WORLD_REGION_BOUNDS):
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return idx
    return len(WORLD_REGION_BOUNDS)


def _spread_pick(items: list[dict[str, Any]], max_n: int) -> list[dict[str, Any]]:
    """Pick up to `max_n` geographically spread items by interleaved lat/lon sorting."""
    if len(items) <= max_n:
        return list(items)
    ordered = sorted(items, key=lambda x: (round(x["latitude"] / 2.0), x["longitude"]))
    idxs = np.linspace(0, len(ordered) - 1, num=max_n, dtype=int)
    seen: set[int] = set()
    picked: list[dict[str, Any]] = []
    for i in idxs:
        ii = int(i)
        if ii not in seen:
            seen.add(ii)
            picked.append(ordered[ii])
    return picked


async def build_grid_manifest(
    max_india: int = 100,
    max_global: int = 120,
    step_deg: float = 0.4,
    out_manifest: Path = MANIFEST_PATH,
) -> list[dict[str, Any]]:
    cpcb = CPCBDataGovClient()
    waqi = WAQIClient()
    try:
        cpcb_raw, waqi_raw = await asyncio.gather(
            cpcb.get_all_stations(wait_timeout=20.0) if cpcb.configured else asyncio.sleep(0, result=[]),
            waqi.get_world_stations() if waqi.configured else asyncio.sleep(0, result=[]),
        )
    finally:
        await asyncio.gather(cpcb.aclose(), waqi.aclose(), return_exceptions=True)

    selected: list[dict[str, Any]] = []
    used_cells: set[tuple[int, int]] = set()
    used_ids: set[str] = set()

    # 1. Always preserve all 12 original training zones first (apples-to-apples benchmark).
    for z in TRAINING_ZONES:
        lat, lon = float(z["latitude"]), float(z["longitude"])
        zid = str(z["id"])
        selected.append(
            {
                "id": zid,
                "name": str(z["name"]),
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "source": "india_base",
                "region": "india_base",
            }
        )
        used_cells.add(_cell_key(lat, lon, step_deg=step_deg))
        used_ids.add(zid)

    # 2. Snap official CPCB stations across India onto unique ~40 km cells.
    india_candidates: list[dict[str, Any]] = []
    for st in cpcb_raw or []:
        lat, lon = float(st["station_lat"]), float(st["station_lon"])
        ck = _cell_key(lat, lon, step_deg=step_deg)
        if ck in used_cells:
            continue
        used_cells.add(ck)
        name = str(st["station_name"]).replace(" (CPCB Official)", "")
        zid = _slugify(name, lat, lon)
        if zid in used_ids:
            continue
        used_ids.add(zid)
        india_candidates.append(
            {
                "id": zid,
                "name": name,
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "source": "cpcb_official",
                "region": "india",
            }
        )

    need_india = max(0, max_india - len(selected))
    picked_india = _spread_pick(india_candidates, need_india)
    selected.extend(picked_india)

    # 3. Snap global WAQI stations onto unique cells, then round-robin pick across all 9 regions!
    by_region: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for st in waqi_raw or []:
        lat, lon = float(st["latitude"]), float(st["longitude"])
        if not (-58.0 <= lat <= 72.0):
            continue
        ck = _cell_key(lat, lon, step_deg=step_deg)
        if ck in used_cells:
            continue
        used_cells.add(ck)
        name = str(st["name"])
        zid = _slugify(name, lat, lon)
        if zid in used_ids:
            continue
        used_ids.add(zid)
        ridx = _region_index(lat, lon)
        by_region[ridx].append(
            {
                "id": zid,
                "name": name,
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "source": "waqi_global",
                "region": f"region_{ridx}",
            }
        )

    # Sort each region spatially before round-robin drawing so coverage spans every continent evenly.
    region_queues: list[list[dict[str, Any]]] = []
    for ridx in sorted(by_region):
        spread = _spread_pick(by_region[ridx], len(by_region[ridx]))
        region_queues.append(spread)

    picked_global: list[dict[str, Any]] = []
    cursor = 0
    while len(picked_global) < max_global and any(region_queues):
        q = region_queues[cursor % len(region_queues)]
        cursor += 1
        if q:
            picked_global.append(q.pop(0))
        region_queues = [rq for rq in region_queues if rq]
        if not region_queues:
            break

    selected.extend(picked_global)

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(
        f"Built grid manifest: {len(selected)} unique ~{step_deg * 111:.0f} km cells "
        f"(12 base + {len(picked_india)} India CPCB + {len(picked_global)} global WAQI) -> {out_manifest}",
        flush=True,
    )
    return selected


def _aggregate_aq_hourly(payload: dict[str, Any]) -> pd.DataFrame:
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
    return df.groupby("date", as_index=False).agg(
        pm2_5=("pm2_5", "mean"),
        pm10=("pm10", "mean"),
        no2=("no2", "mean"),
        so2=("so2", "mean"),
        o3=("o3", "mean"),
        o3_max8h=("o3_8h", "max"),
    )


def _extract_wx_daily(payload: dict[str, Any]) -> pd.DataFrame:
    daily = payload["daily"]
    return pd.DataFrame(
        {
            "date": pd.to_datetime(daily["time"]).normalize(),
            "at": pd.to_numeric(daily["temperature_2m_mean"], errors="coerce"),
            "rh": pd.to_numeric(daily["relative_humidity_2m_mean"], errors="coerce"),
            "ws": pd.to_numeric(daily["wind_speed_10m_mean"], errors="coerce"),
            "wd": pd.to_numeric(daily["wind_direction_10m_dominant"], errors="coerce"),
            "bp": pd.to_numeric(daily["surface_pressure_mean"], errors="coerce"),
        }
    )


def _clean_zone_df(aq_daily: pd.DataFrame, wx_daily: pd.DataFrame, zone: dict[str, Any]) -> pd.DataFrame:
    merged = aq_daily.merge(wx_daily, on="date", how="inner")
    merged["zone"] = zone["id"]
    merged["lat"] = float(zone["latitude"])
    merged["lon"] = float(zone["longitude"])
    num_cols = ["pm2_5", "pm10", "no2", "so2", "o3", "o3_max8h", "at", "rh", "ws", "bp"]
    merged = merged.sort_values("date").reset_index(drop=True)
    merged[num_cols] = merged[num_cols].interpolate(method="linear", limit=3)
    merged["wd"] = merged["wd"].ffill().bfill()
    merged = merged.dropna(subset=["pm2_5", "pm10", "no2", "so2", "o3"], how="all")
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
    merged = merged[col_order].copy()
    merged["date"] = merged["date"].dt.strftime("%Y-%m-%d")
    for c in ["pm2_5", "pm10", "no2", "so2", "o3", "o3_max8h", "at", "rh", "ws", "wd", "bp"]:
        merged[c] = merged[c].round(4)
    return merged


def _fetch_batch_with_retry(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    retries: int = 4,
) -> list[dict[str, Any]]:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = client.get(url, params=params)
            if resp.status_code == 429:
                wait = 15.0 * attempt
                print(f"  HTTP 429 rate limit; backing off {wait:.0f}s (attempt {attempt}/{retries})...", flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else [data]
        except Exception as exc:
            last_exc = exc
            wait = 5.0 * attempt
            print(f"  Retry {attempt}/{retries} ({type(exc).__name__}: {exc}); waiting {wait:.0f}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed fetching {url} after {retries} retries: {last_exc}")


def fetch_global_dataset(
    zones: list[dict[str, Any]],
    start_date: str,
    end_date: str,
    out_path: Path = DEFAULT_OUT_PATH,
    cache_dir: Path = CACHE_DIR,
    batch_size: int = 4,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Seed the 12 original India zones from existing CSV (saves API calls + exact alignment).
    if INDIA_BASE_CSV.is_file():
        base_df = pd.read_csv(INDIA_BASE_CSV)
        for zid, grp in base_df.groupby("zone"):
            ckpt = cache_dir / f"{zid}.csv"
            if not ckpt.is_file():
                grp.sort_values("date").to_csv(ckpt, index=False)

    pending: list[dict[str, Any]] = []
    done_count = 0
    for z in zones:
        ckpt = cache_dir / f"{z['id']}.csv"
        if ckpt.is_file() and ckpt.stat().st_size > 1000:
            done_count += 1
        else:
            pending.append(z)

    print(f"Checkpoints: {done_count} already cached, {len(pending)} remaining to fetch (batch={batch_size}).", flush=True)

    t_start = time.perf_counter()
    with httpx.Client(timeout=90.0, headers={"Accept-Encoding": "gzip"}) as client:
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            lats = ",".join(f"{z['latitude']:.4f}" for z in batch)
            lons = ",".join(f"{z['longitude']:.4f}" for z in batch)
            bnum = i // batch_size + 1
            btot = (len(pending) + batch_size - 1) // batch_size
            t0 = time.perf_counter()

            try:
                aq_list = _fetch_batch_with_retry(
                    client,
                    OPEN_METEO_AQ_URL,
                    {
                        "latitude": lats,
                        "longitude": lons,
                        "start_date": start_date,
                        "end_date": end_date,
                        "hourly": AQ_HOURLY_VARS,
                        "timezone": TIMEZONE,
                    },
                )
                time.sleep(0.8)
                wx_list = _fetch_batch_with_retry(
                    client,
                    OPEN_METEO_ARCHIVE_WEATHER_URL,
                    {
                        "latitude": lats,
                        "longitude": lons,
                        "start_date": start_date,
                        "end_date": end_date,
                        "daily": WX_DAILY_VARS,
                        "timezone": TIMEZONE,
                        "wind_speed_unit": "ms",
                    },
                )
            except Exception as exc:
                print(f"  Batch {bnum}/{btot} FAILED ({exc}); continuing with next batch (re-run to resume).", flush=True)
                time.sleep(4.0)
                continue

            saved_here = 0
            for z, aq_item, wx_item in zip(batch, aq_list, wx_list):
                try:
                    aq_d = _aggregate_aq_hourly(aq_item)
                    wx_d = _extract_wx_daily(wx_item)
                    clean = _clean_zone_df(aq_d, wx_d, z)
                    if len(clean) >= 400:
                        clean.to_csv(cache_dir / f"{z['id']}.csv", index=False)
                        saved_here += 1
                except Exception as exc:
                    print(f"  Skipping '{z['id']}' parse error: {exc}", flush=True)

            elapsed = time.perf_counter() - t0
            total_el = time.perf_counter() - t_start
            print(
                f"  Batch {bnum:2d}/{btot} | saved {saved_here}/{len(batch)} | "
                f"{elapsed:5.1f}s (total {total_el / 60:.1f} min)",
                flush=True,
            )
            time.sleep(5.0)

    # Consolidate all saved checkpoints belonging to the manifest into one clean training CSV.
    frames: list[pd.DataFrame] = []
    for z in zones:
        ckpt = cache_dir / f"{z['id']}.csv"
        if ckpt.is_file() and ckpt.stat().st_size > 1000:
            frames.append(pd.read_csv(ckpt))

    if not frames:
        raise RuntimeError("No cached zone CSVs available to build global training dataset.")

    full = pd.concat(frames, ignore_index=True).sort_values(["zone", "date"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(out_path, index=False)
    print(
        f"\nSaved {len(full):,} rows across {full['zone'].nunique()}/{len(zones)} zones -> {out_path} "
        f"({out_path.stat().st_size / (1024 * 1024):.2f} MB)",
        flush=True,
    )
    return out_path


def main() -> None:
    default_end = (date.today() - timedelta(days=5)).isoformat()
    parser = argparse.ArgumentParser(description="Build Option-A deduplicated global grid & fetch Open-Meteo archive.")
    parser.add_argument("--start-date", default="2022-08-05")
    parser.add_argument("--end-date", default=default_end)
    parser.add_argument("--max-india", type=int, default=90, help="Target India grid cells (incl. 12 base zones)")
    parser.add_argument("--max-global", type=int, default=110, help="Target non-India global grid cells")
    parser.add_argument("--step-deg", type=float, default=0.4, help="Grid cell size in degrees (~0.4° ≈ 44 km)")
    parser.add_argument("--batch-size", type=int, default=4, help="Coordinates per Open-Meteo batch call")
    parser.add_argument("--rebuild-manifest", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH))
    args = parser.parse_args()

    if MANIFEST_PATH.is_file() and not args.rebuild_manifest:
        zones = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        print(f"Loaded existing manifest ({len(zones)} cells) from {MANIFEST_PATH}.", flush=True)
    else:
        zones = asyncio.run(
            build_grid_manifest(
                max_india=args.max_india,
                max_global=args.max_global,
                step_deg=args.step_deg,
                out_manifest=MANIFEST_PATH,
            )
        )

    fetch_global_dataset(
        zones=zones,
        start_date=args.start_date,
        end_date=args.end_date,
        out_path=Path(args.out),
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
