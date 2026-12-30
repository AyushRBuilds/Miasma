"""Async official CPCB `data.gov.in` client (resource `3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`).

IMPORTANT (verified live against `OpenAQ v3` raw µg/m³):
  - `data.gov.in` requires a browser-like `User-Agent` header (otherwise requests hang/timeout).
  - `avg_value` in resource `3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69` is the **official CPCB NAQI
    sub-index (0..500)**, NOT raw µg/m³ or mg/m³! We invert each sub-index back into canonical
    physical units (µg/m³; CO in mg/m³) via `invert_cpcb_sub_index` so both `IN · CPCB` and
    `US · EPA` AQI plus XGBoost (delta) anchors stay scientifically exact.
  - Paginates/fetches all ~3,900+ records across India once per 10-min TTL cache.

Security: `DATA_GOV_IN_API_KEY` is never logged or included in error messages.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from backend.config import (
    CACHE_TTL_SECONDS,
    DATA_DIR,
    DATA_GOV_IN_API_KEY,
    DATA_GOV_IN_BASE_URL,
    DATA_GOV_IN_RESOURCE_ID,
    HTTP_TIMEOUT_SECONDS,
    WAQI_MAX_STATION_DISTANCE_KM,
)
from backend.services.aqi import assess_aqi, invert_cpcb_sub_index
from backend.services.open_meteo import TTLCache

logger = logging.getLogger("miasma.cpcb_datagov")

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36",
    "Accept": "application/json",
}

_POLLUTANT_ID_MAP: dict[str, str] = {
    "PM2.5": "pm2_5",
    "PM10": "pm10",
    "NO2": "no2",
    "SO2": "so2",
    "OZONE": "o3",
    "O3": "o3",
    "CO": "co",
    "NH3": "nh3",
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


CPCB_FETCH_TIMEOUT_SECONDS = 240.0  # Live probe measured 5s..212s on api.data.gov.in; runs strictly in background
CPCB_FRESH_TTL_SECONDS = 1800  # 30 minutes (CPCB updates hourly)
CPCB_DISK_MAX_AGE_SECONDS = 86400  # 24 hours max age for disk snapshot
CPCB_DISK_CACHE_PATH = DATA_DIR / "cpcb_cache.json"


class CPCBDataGovClient:
    """Queries India's official `data.gov.in` real-time CPCB CAAQMS endpoint."""

    def __init__(
        self,
        api_key: str = DATA_GOV_IN_API_KEY,
        resource_id: str = DATA_GOV_IN_RESOURCE_ID,
        base_url: str = DATA_GOV_IN_BASE_URL,
        max_distance_km: float = WAQI_MAX_STATION_DISTANCE_KM,
        ttl_seconds: int = CACHE_TTL_SECONDS,
        timeout: float = HTTP_TIMEOUT_SECONDS,
        disk_cache_path: Path | None = CPCB_DISK_CACHE_PATH,
    ):
        self.api_key = api_key.strip()
        self.resource_id = resource_id.strip()
        self.base_url = base_url.rstrip("/")
        self.max_distance_km = max_distance_km
        self.timeout = timeout
        self.fresh_ttl_seconds = max(CPCB_FRESH_TTL_SECONDS, ttl_seconds)
        self.disk_cache_path = None if os.getenv("PYTEST_CURRENT_TEST") else disk_cache_path
        self.cache = TTLCache(ttl_seconds=self.fresh_ttl_seconds)
        self._lock = asyncio.Lock()
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._last_stations: list[dict[str, Any]] = []
        self._refresh_task: asyncio.Task[None] | None = None
        self._disk_loaded = False

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.resource_id)

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            self._client = httpx.AsyncClient(
                timeout=max(CPCB_FETCH_TIMEOUT_SECONDS, self.timeout),
                headers=_HEADERS,
            )
            self._client_loop = loop
        return self._client

    def _load_disk_cache_once(self) -> None:
        if self._disk_loaded:
            return
        self._disk_loaded = True
        if self.disk_cache_path is None or not self.disk_cache_path.is_file():
            return
        try:
            payload = json.loads(self.disk_cache_path.read_text(encoding="utf-8"))
            saved_at = float(payload.get("saved_at_epoch") or 0.0)
            stations = payload.get("stations") or []
            age = time.time() - saved_at
            if stations and 0 <= age <= CPCB_DISK_MAX_AGE_SECONDS:
                self._last_stations = stations
                remaining_ttl = max(0.0, self.fresh_ttl_seconds - age)
                if remaining_ttl > 0:
                    self.cache.set("cpcb_datagov_all", stations, ttl_seconds=int(remaining_ttl))
                logger.info(
                    "Loaded %d CPCB stations from disk cache (age %.1f min).",
                    len(stations),
                    age / 60.0,
                )
        except Exception as exc:
            logger.warning("Ignoring unreadable CPCB disk cache (%s).", type(exc).__name__)

    def _save_disk_cache(self, stations: list[dict[str, Any]]) -> None:
        if self.disk_cache_path is None or not stations:
            return
        try:
            self.disk_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.disk_cache_path.with_suffix(".json.tmp")
            payload = {"saved_at_epoch": time.time(), "stations": stations}
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            tmp_path.replace(self.disk_cache_path)
        except Exception as exc:
            logger.warning("Failed to persist CPCB disk cache (%s).", type(exc).__name__)

    def _schedule_background_refresh(self) -> None:
        if os.getenv("PYTEST_CURRENT_TEST"):
            return
        if self._refresh_task is not None and not self._refresh_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
            self._refresh_task = loop.create_task(self._fetch_all_stations(force_refresh=True))
        except RuntimeError:
            pass

    async def aclose(self) -> None:
        if self._refresh_task is not None and not self._refresh_task.done():
            self._refresh_task.cancel()
            try:
                await self._refresh_task
            except (asyncio.CancelledError, Exception):
                pass
        self._refresh_task = None
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._client_loop = None

    async def _fetch_all_stations(self, force_refresh: bool = False) -> list[dict[str, Any]]:
        self._load_disk_cache_once()
        cache_key = "cpcb_datagov_all"
        if not force_refresh:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached
            # Stale-while-revalidate: serve last good snapshot immediately and refresh in background.
            if self._last_stations:
                self._schedule_background_refresh()
                return self._last_stations

        async with self._lock:
            if not force_refresh:
                cached = self.cache.get(cache_key)
                if cached is not None:
                    return cached
            try:
                def _fetch_pages_urllib() -> list[dict[str, Any]]:
                    # Use stdlib urllib in a worker thread: api.data.gov.in frequently stalls httpx
                    # TLS/stream handshakes, while urllib completes the same 1.65 MB payload in ~5s.
                    collected: list[dict[str, Any]] = []
                    offset = 0
                    page_size = 5000
                    for _ in range(3):
                        params = urllib.parse.urlencode(
                            {
                                "api-key": self.api_key,
                                "format": "json",
                                "limit": page_size,
                                "offset": offset,
                            }
                        )
                        req = urllib.request.Request(
                            f"{self.base_url}/{self.resource_id}?{params}",
                            headers=_HEADERS,
                        )
                        with urllib.request.urlopen(req, timeout=CPCB_FETCH_TIMEOUT_SECONDS) as resp:
                            payload = json.loads(resp.read().decode("utf-8"))
                        batch = payload.get("records") or []
                        collected.extend(batch)
                        total = int(payload.get("total") or len(collected))
                        if len(collected) >= total or not batch:
                            break
                        offset += len(batch)
                    return collected

                t0 = time.perf_counter()
                records = await asyncio.wait_for(
                    asyncio.to_thread(_fetch_pages_urllib),
                    timeout=CPCB_FETCH_TIMEOUT_SECONDS + 5.0,
                )
                elapsed = time.perf_counter() - t0
            except Exception as exc:
                logger.warning("data.gov.in CPCB lookup failed (%s).", type(exc).__name__)
                stale = self._last_stations or self.cache.get(cache_key, allow_stale=True)
                return stale if stale is not None else []

            grouped: dict[str, dict[str, Any]] = {}
            now_ts = datetime.now(timezone.utc).timestamp()
            ist = timezone(timedelta(hours=5, minutes=30))

            for rec in records:
                st_name = str(rec.get("station") or "").strip()
                if not st_name:
                    continue
                raw_avg = str(rec.get("avg_value") or "").strip()
                if not raw_avg or raw_avg.upper() in {"NA", "N/A", "NONE", "-"}:
                    continue
                try:
                    s_lat = float(rec.get("latitude"))
                    s_lon = float(rec.get("longitude"))
                    sub_idx = float(raw_avg)
                except (TypeError, ValueError):
                    continue
                pid = _POLLUTANT_ID_MAP.get(str(rec.get("pollutant_id") or "").strip().upper())
                if not pid or not math.isfinite(sub_idx) or not (0.0 <= sub_idx <= 500.0):
                    continue

                last_update = str(rec.get("last_update") or "").strip()
                obs_epoch: float | None = None
                if last_update:
                    try:
                        dt = datetime.strptime(last_update, "%d-%m-%Y %H:%M:%S").replace(tzinfo=ist)
                        obs_epoch = dt.timestamp()
                        if (now_ts - obs_epoch) / 3600.0 > 24.0:
                            continue
                    except ValueError:
                        pass

                conc = invert_cpcb_sub_index(pid, sub_idx)
                if conc is None:
                    continue

                entry = grouped.setdefault(
                    st_name,
                    {
                        "source": "live_cpcb_datagov",
                        "station_name": f"{st_name} (CPCB Official)",
                        "station_url": f"https://data.gov.in/resource/{self.resource_id}",
                        "station_lat": round(s_lat, 5),
                        "station_lon": round(s_lon, 5),
                        "observed_at": f"{last_update} IST" if last_update else "",
                        "_obs_epoch": obs_epoch or 0.0,
                        "reported_us_aqi": None,
                        "pollutants_ug_m3": {p: None for p in ("pm2_5", "pm10", "no2", "so2", "o3")},
                        "extra_pollutants": {},
                        "official_cpcb_sub_indices": {},
                        "weather": {},
                    },
                )
                if obs_epoch is not None and obs_epoch >= float(entry.get("_obs_epoch") or 0.0):
                    entry["_obs_epoch"] = obs_epoch
                    entry["observed_at"] = f"{last_update} IST"
                entry["official_cpcb_sub_indices"][pid] = int(round(sub_idx))
                if pid in entry["pollutants_ug_m3"]:
                    entry["pollutants_ug_m3"][pid] = conc
                else:
                    entry["extra_pollutants"][pid] = conc

            stations = []
            for st in grouped.values():
                if any(v is not None for v in st["pollutants_ug_m3"].values()):
                    st.pop("_obs_epoch", None)
                    stations.append(st)
            if stations:
                self._last_stations = stations
                self._save_disk_cache(stations)
                self.cache.set(cache_key, stations, ttl_seconds=self.fresh_ttl_seconds)
                logger.info(
                    "Refreshed CPCB data.gov.in cache: %d stations (%d records) in %.2fs.",
                    len(stations),
                    len(records),
                    elapsed,
                )
            else:
                self.cache.set(cache_key, [], ttl_seconds=60)
                if self._last_stations:
                    return self._last_stations
            return stations

    async def warm_cache(self) -> int:
        """Pre-fetch nationwide CPCB stations (serving disk cache immediately if present)."""
        if not self.configured:
            return 0
        self._load_disk_cache_once()
        cached = self.cache.get("cpcb_datagov_all")
        if cached is not None:
            return len(cached)
        if self._last_stations:
            # Disk snapshot is valid (<24h); serve immediately and refresh in background.
            self._schedule_background_refresh()
            return len(self._last_stations)
        stations = await self._fetch_all_stations(force_refresh=True)
        return len(stations)

    async def get_all_stations(self, wait_timeout: float | None = 3.0) -> list[dict[str, Any]]:
        """Return all cached official CPCB stations across India (~550+), bounded by `wait_timeout`."""
        if not self.configured:
            return []
        self._load_disk_cache_once()
        cached = self.cache.get("cpcb_datagov_all")
        if cached is not None:
            return cached
        if self._last_stations:
            self._schedule_background_refresh()
            return self._last_stations
        try:
            if wait_timeout is not None:
                return await asyncio.wait_for(self._fetch_all_stations(), timeout=wait_timeout)
            return await self._fetch_all_stations()
        except asyncio.TimeoutError:
            stale = self._last_stations or self.cache.get("cpcb_datagov_all", allow_stale=True)
            return stale if stale is not None else []

    async def get_stations_in_bounds(
        self,
        lat_min: float,
        lon_min: float,
        lat_max: float,
        lon_max: float,
        wait_timeout: float | None = 2.0,
    ) -> list[dict[str, Any]]:
        """Filter cached official CPCB stations inside a bounding box (zero extra HTTP when warm)."""
        stations = await self.get_all_stations(wait_timeout=wait_timeout)
        return [
            st
            for st in stations
            if lat_min <= float(st["station_lat"]) <= lat_max
            and lon_min <= float(st["station_lon"]) <= lon_max
        ]

    @staticmethod
    def to_station_rows(stations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert CPCB raw station dicts into unified Leaderboard & CleanPath IDW rows."""
        rows: list[dict[str, Any]] = []
        for st in stations:
            poll = st.get("pollutants_ug_m3") or {}
            extra = st.get("extra_pollutants") or {}
            aqi_inputs: dict[str, float | None] = dict(poll)
            aqi_inputs.update(extra)
            official_si = st.get("official_cpcb_sub_indices") or None
            in_info = assess_aqi(aqi_inputs, scale="in", official_sub_indices=official_si)
            us_info = assess_aqi(aqi_inputs, scale="us")
            if us_info["aqi"] == 0 and in_info["aqi"] == 0:
                continue
            pm25 = poll.get("pm2_5")
            no2 = poll.get("no2")
            rows.append(
                {
                    "uid": None,
                    "source": "cpcb_official",
                    "name": str(st["station_name"]),
                    "latitude": float(st["station_lat"]),
                    "longitude": float(st["station_lon"]),
                    "us_aqi": int(us_info["aqi"]),
                    "in_aqi": int(in_info["aqi"]),
                    "in_category": str(in_info["category"]),
                    "in_color": str(in_info["color"]),
                    "est_pm25_ug_m3": round(float(pm25), 2) if pm25 is not None else None,
                    "est_no2_ug_m3": round(float(no2), 2) if no2 is not None else None,
                    "exact_pm25": pm25 is not None,
                    "observed_at": st.get("observed_at") or None,
                    "age_hours": None,
                    "is_delayed": False,
                }
            )
        return rows

    async def get_nearest_station(self, lat: float, lon: float) -> dict[str, Any] | None:
        if not self.configured:
            return None
        stations = await self._fetch_all_stations()
        best: tuple[float, dict[str, Any]] | None = None
        for st in stations:
            d = _haversine_km(lat, lon, float(st["station_lat"]), float(st["station_lon"]))
            if d <= self.max_distance_km and (best is None or d < best[0]):
                best = (d, st)
        if best is None:
            return None
        out = dict(best[1])
        out["distance_km"] = round(best[0], 2)
        return out
