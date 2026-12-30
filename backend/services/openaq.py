"""Async OpenAQ v3 client fetching raw physical µg/m³ readings from CPCB/CAAQMS stations.

Unlike WAQI (which returns US EPA sub-indices requiring inversion), OpenAQ v3 returns
direct physical concentrations (µg/m³ / ppb / ppm), eliminating rounding drift when
calculating CPCB NAQI or US EPA (2024) AQI and anchoring XGBoost (delta) forecasts.

Security: `OPENAQ_API_KEY` is passed strictly via the `X-API-Key` header and never logged.
"""

from __future__ import annotations

import asyncio
import logging
import math
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncIterator

import httpx

from backend.config import (
    CACHE_TTL_SECONDS,
    HTTP_TIMEOUT_SECONDS,
    OPENAQ_API_KEY,
    OPENAQ_BASE_URL,
    WAQI_MAX_STATION_DISTANCE_KM,
)
from backend.services.open_meteo import TTLCache

logger = logging.getLogger("miasma.openaq")

_PARAM_MAP: dict[str, str] = {
    "pm25": "pm2_5",
    "pm2.5": "pm2_5",
    "pm10": "pm10",
    "no2": "no2",
    "so2": "so2",
    "o3": "o3",
    "co": "co",
    "nh3": "nh3",
}

_WX_MAP: dict[str, str] = {
    "temperature": "at",
    "relativehumidity": "rh",
    "wind_speed": "ws",
    "wind_direction": "wd",
}

# Approximate mass conversions at 25°C, 1 atm (ppm/ppb -> µg/m³)
_PPB_TO_UG_M3: dict[str, float] = {
    "no2": 1.88,
    "so2": 2.62,
    "o3": 1.962,
    "nh3": 0.696,
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def normalize_openaq_value(param_key: str, value: float, unit: str) -> float | None:
    """Convert raw OpenAQ reading into canonical Miasma units (µg/m³; CO in mg/m³)."""
    if not math.isfinite(value) or value < 0:
        return None
    u = unit.strip().lower().replace("μ", "µ")

    if param_key == "co":
        if "mg/m" in u:
            return round(value, 3)
        if "µg/m" in u or "ug/m" in u:
            return round(value / 1000.0, 3)
        if u == "ppm":
            return round(value * 1.145, 3)
        if u == "ppb":
            return round(value * 0.001145, 3)
        return None

    # PM2.5, PM10, NO2, SO2, O3, NH3 -> µg/m³
    if "µg/m" in u or "ug/m" in u:
        return round(value, 2)
    if "mg/m" in u:
        return round(value * 1000.0, 2)
    if u == "ppb" and param_key in _PPB_TO_UG_M3:
        return round(value * _PPB_TO_UG_M3[param_key], 2)
    if u == "ppm" and param_key in _PPB_TO_UG_M3:
        return round(value * _PPB_TO_UG_M3[param_key] * 1000.0, 2)
    return None


def _is_sane_weather(key: str, val: float) -> bool:
    if not math.isfinite(val):
        return False
    if key == "at":
        return -10.0 <= val <= 55.0
    if key == "rh":
        return 0.0 <= val <= 100.0
    if key == "ws":
        return 0.0 <= val <= 25.0
    if key == "wd":
        return 0.0 <= val <= 360.0
    return False


def _parse_age_hours(iso_ts: str | None, now_ts: float) -> float | None:
    if not iso_ts:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (now_ts - dt.timestamp()) / 3600.0
    except Exception:
        return None


class OpenAQClient:
    """Fetches nearest fresh CPCB/CAAQMS ground station from OpenAQ API v3."""

    def __init__(
        self,
        api_key: str = OPENAQ_API_KEY,
        base_url: str = OPENAQ_BASE_URL,
        max_distance_km: float = WAQI_MAX_STATION_DISTANCE_KM,
        ttl_seconds: int = CACHE_TTL_SECONDS,
        timeout: float = HTTP_TIMEOUT_SECONDS,
    ):
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.max_distance_km = max_distance_km
        self.timeout = timeout
        self.cache = TTLCache(ttl_seconds=ttl_seconds)
        self._inflight: dict[str, asyncio.Lock] = {}
        self._inflight_counts: dict[str, int] = {}
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                headers={"X-API-Key": self.api_key},
            )
            self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._client_loop = None

    @asynccontextmanager
    async def _key_lock(self, key: str) -> AsyncIterator[None]:
        lock = self._inflight.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._inflight[key] = lock
        self._inflight_counts[key] = self._inflight_counts.get(key, 0) + 1
        try:
            async with lock:
                yield
        finally:
            remaining = self._inflight_counts.get(key, 1) - 1
            if remaining <= 0:
                self._inflight_counts.pop(key, None)
                self._inflight.pop(key, None)
            else:
                self._inflight_counts[key] = remaining

    async def get_nearest_station(
        self,
        lat: float,
        lon: float,
        max_age_hours: float = 24.0,
    ) -> dict[str, Any] | None:
        """Return nearest fresh OpenAQ v3 station within `max_distance_km` and `max_age_hours`."""
        if not self.configured:
            return None

        cache_key = f"openaq:{round(lat, 3)}:{round(lon, 3)}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached if cached != "__NONE__" else None

        async with self._key_lock(cache_key):
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached if cached != "__NONE__" else None

            client = self._get_client()
            radius_m = int(min(25000, max(1000, self.max_distance_km * 1000)))
            try:
                resp = await client.get(
                    f"{self.base_url}/locations",
                    params={"coordinates": f"{lat:.4f},{lon:.4f}", "radius": radius_m, "limit": 25},
                )
                resp.raise_for_status()
                locations = resp.json().get("results") or []
            except Exception as exc:
                logger.warning("OpenAQ locations lookup failed (%s).", type(exc).__name__)
                stale = self.cache.get(cache_key, allow_stale=True)
                return stale if (stale is not None and stale != "__NONE__") else None

            now_ts = datetime.now(timezone.utc).timestamp()
            fresh_candidates: list[tuple[float, dict[str, Any]]] = []
            for loc in locations:
                dt_last = (loc.get("datetimeLast") or {}).get("utc")
                age_h = _parse_age_hours(dt_last, now_ts)
                if age_h is None or age_h > max_age_hours or age_h < -1.0:
                    continue
                coords = loc.get("coordinates") or {}
                s_lat, s_lon = coords.get("latitude"), coords.get("longitude")
                if s_lat is None or s_lon is None:
                    continue
                dist_km = _haversine_km(lat, lon, float(s_lat), float(s_lon))
                if dist_km > self.max_distance_km:
                    continue
                sensors = loc.get("sensors") or []
                has_pm = any(
                    str((s.get("parameter") or {}).get("name", "")).lower() in {"pm25", "pm2.5", "pm10"}
                    for s in sensors
                )
                if has_pm:
                    fresh_candidates.append((dist_km, loc))

            if not fresh_candidates:
                self.cache.set(cache_key, "__NONE__", ttl_seconds=180)
                return None

            fresh_candidates.sort(key=lambda item: item[0])
            top_candidates = [item for item in fresh_candidates[:3] if item[1].get("id") is not None]

            async def _fetch_latest(loc_id: Any) -> list[dict[str, Any]] | None:
                try:
                    rl = await client.get(f"{self.base_url}/locations/{loc_id}/latest")
                    rl.raise_for_status()
                    return rl.json().get("results") or []
                except Exception as exc:
                    logger.warning("OpenAQ latest lookup failed for id=%s (%s).", loc_id, type(exc).__name__)
                    return None

            latest_batches = await asyncio.gather(*(_fetch_latest(loc["id"]) for _, loc in top_candidates))
            for (dist_km, loc), latest_items in zip(top_candidates, latest_batches):
                if latest_items is None:
                    continue
                loc_id = loc.get("id")

                sensor_meta: dict[int, tuple[str, str]] = {}
                for s in loc.get("sensors") or []:
                    sid = s.get("id")
                    param = s.get("parameter") or {}
                    if sid is not None and param.get("name"):
                        sensor_meta[int(sid)] = (str(param["name"]).lower(), str(param.get("units") or ""))

                pollutants: dict[str, float | None] = {p: None for p in ("pm2_5", "pm10", "no2", "so2", "o3")}
                extra_pollutants: dict[str, float] = {}
                weather: dict[str, float | None] = {}
                latest_ts = ""

                for item in latest_items:
                    sid = item.get("sensorsId")
                    val = item.get("value")
                    obs_utc = (item.get("datetime") or {}).get("utc")
                    if sid is None or val is None or int(sid) not in sensor_meta:
                        continue
                    item_age = _parse_age_hours(obs_utc, now_ts)
                    if item_age is None or item_age > max_age_hours or item_age < -1.0:
                        continue
                    try:
                        fval = float(val)
                    except (TypeError, ValueError):
                        continue

                    pname, unit = sensor_meta[int(sid)]
                    if pname in _PARAM_MAP:
                        our_k = _PARAM_MAP[pname]
                        norm_v = normalize_openaq_value(our_k, fval, unit)
                        if norm_v is None:
                            continue
                        if our_k in pollutants:
                            pollutants[our_k] = norm_v
                        else:
                            extra_pollutants[our_k] = norm_v
                        if obs_utc and str(obs_utc) > latest_ts:
                            latest_ts = str(obs_utc)
                    elif pname in _WX_MAP:
                        wk = _WX_MAP[pname]
                        if _is_sane_weather(wk, fval):
                            weather[wk] = round(fval, 2)

                if not any(v is not None for v in pollutants.values()):
                    continue

                provider_name = str((loc.get("provider") or {}).get("name") or "OpenAQ")
                coords = loc.get("coordinates") or {}
                parsed = {
                    "source": "live_openaq_station",
                    "station_name": f"{loc.get('name') or 'OpenAQ Station'} ({provider_name})",
                    "station_url": f"https://explore.openaq.org/locations/{loc_id}",
                    "station_lat": round(float(coords["latitude"]), 5),
                    "station_lon": round(float(coords["longitude"]), 5),
                    "distance_km": round(dist_km, 2),
                    "observed_at": latest_ts or str((loc.get("datetimeLast") or {}).get("utc") or ""),
                    "reported_us_aqi": None,
                    "pollutants_ug_m3": pollutants,
                    "extra_pollutants": extra_pollutants,
                    "weather": weather,
                }
                self.cache.set(cache_key, parsed, ttl_seconds=300)
                return parsed

            self.cache.set(cache_key, "__NONE__", ttl_seconds=180)
            return None
