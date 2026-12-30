"""Async WAQI / AQICN client for live physical CPCB/MPCB ground-station Day-0 fusion.

IMPORTANT:
  - WAQI `iaqi` pollutant entries are US EPA sub-indices (NOT raw µg/m³ concentrations).
    We invert them back to µg/m³ via `invert_us_epa_sub_index` before computing CPCB NAQI
    or calibrating XGBoost (delta) forecasts.
  - The WAQI API token is never logged or included in error messages.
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
    INDIA_CITY_BOUNDS,
    WAQI_API_TOKEN,
    WAQI_BASE_URL,
    WAQI_MAX_STATION_DISTANCE_KM,
    WORLD_REGION_BOUNDS,
)
from backend.services.aqi import invert_us_epa_sub_index
from backend.services.open_meteo import TTLCache

logger = logging.getLogger("miasma.waqi")

_WAQI_KEY_MAP: dict[str, str] = {
    "pm25": "pm2_5",
    "pm10": "pm10",
    "no2": "no2",
    "so2": "so2",
    "o3": "o3",
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


class WAQIClient:
    """Fetches nearest physical monitoring station readings from WAQI / AQICN."""

    def __init__(
        self,
        token: str = WAQI_API_TOKEN,
        base_url: str = WAQI_BASE_URL,
        max_distance_km: float = WAQI_MAX_STATION_DISTANCE_KM,
        ttl_seconds: int = CACHE_TTL_SECONDS,
        timeout: float = HTTP_TIMEOUT_SECONDS,
    ):
        self.token = token.strip()
        self.base_url = base_url.rstrip("/")
        self.max_distance_km = max_distance_km
        self.timeout = timeout
        self.cache = TTLCache(ttl_seconds=ttl_seconds)
        self._inflight: dict[str, asyncio.Lock] = {}
        self._inflight_counts: dict[str, int] = {}
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                limits=httpx.Limits(max_connections=30, max_keepalive_connections=15),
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

    @property
    def configured(self) -> bool:
        return bool(self.token)

    def _parse_feed_data(self, lat: float, lon: float, data: dict[str, Any], max_age_hours: float = 24.0) -> dict[str, Any] | None:
        city = data.get("city") or {}
        geo = city.get("geo")
        if not (isinstance(geo, list) and len(geo) == 2):
            return None

        st_lat, st_lon = float(geo[0]), float(geo[1])
        dist_km = _haversine_km(lat, lon, st_lat, st_lon)
        if dist_km > self.max_distance_km:
            return None

        time_info = data.get("time") or {}
        ts_unix = time_info.get("v")
        if isinstance(ts_unix, (int, float)):
            age_hours = (datetime.now(timezone.utc).timestamp() - float(ts_unix)) / 3600.0
            if age_hours > max_age_hours:
                return None

        iaqi = data.get("iaqi") or {}
        pollutants_ug_m3: dict[str, float | None] = {p: None for p in _WAQI_KEY_MAP.values()}
        raw_iaqi: dict[str, float] = {}
        for waqi_k, our_k in _WAQI_KEY_MAP.items():
            entry = iaqi.get(waqi_k)
            if isinstance(entry, dict) and entry.get("v") is not None:
                try:
                    sub_idx = float(entry["v"])
                except (TypeError, ValueError):
                    continue
                if 0.0 <= sub_idx <= 500.0:
                    raw_iaqi[our_k] = sub_idx
                    pollutants_ug_m3[our_k] = invert_us_epa_sub_index(our_k, sub_idx)

        if not any(v is not None for v in pollutants_ug_m3.values()):
            return None

        weather = {
            "at": _extract_iaqi_float(iaqi, "t"),
            "rh": _extract_iaqi_float(iaqi, "h"),
            "ws": _extract_iaqi_float(iaqi, "w"),
            "bp": _extract_iaqi_float(iaqi, "p"),
        }
        observed_at = str(time_info.get("iso") or time_info.get("s") or "")

        return {
            "station_name": str(city.get("name") or "Nearby Station"),
            "station_url": str(city.get("url") or "https://aqicn.org/"),
            "station_lat": round(st_lat, 5),
            "station_lon": round(st_lon, 5),
            "distance_km": round(dist_km, 2),
            "observed_at": observed_at,
            "reported_us_aqi": int(data["aqi"]) if isinstance(data.get("aqi"), (int, float)) else None,
            "dominant_pollutant_raw": str(data.get("dominentpol") or ""),
            "pollutants_ug_m3": pollutants_ug_m3,
            "raw_us_iaqi": raw_iaqi,
            "weather": weather,
        }

    async def _fetch_feed_by_uid(self, uid: int | str) -> dict[str, Any] | None:
        cache_key = f"waqi_uid:{uid}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached if cached != "__NONE__" else None
        try:
            client = self._get_client()
            resp = await client.get(f"{self.base_url}/feed/@{uid}/", params={"token": self.token})
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") == "ok" and isinstance(payload.get("data"), dict):
                self.cache.set(cache_key, payload["data"], ttl_seconds=300)
                return payload["data"]
        except Exception as exc:
            logger.warning("WAQI UID lookup failed (%s).", type(exc).__name__)
        self.cache.set(cache_key, "__NONE__", ttl_seconds=60)
        return None

    async def enrich_stations_exact_pm25(
        self,
        stations: list[dict[str, Any]],
        max_stations: int = 6,
    ) -> tuple[list[dict[str, Any]], int]:
        """Replace overall-AQI PM2.5 proxy with exact `iaqi.pm25` (& `iaqi.no2`) where available."""
        if not self.configured or not stations:
            return stations, 0
        targets = [s for s in stations if s.get("uid") is not None][:max_stations]
        if not targets:
            return stations, 0

        feeds = await asyncio.gather(*(self._fetch_feed_by_uid(s["uid"]) for s in targets))
        by_uid: dict[Any, dict[str, Any]] = {}
        for st, feed in zip(targets, feeds):
            if feed:
                by_uid[st["uid"]] = feed

        enriched: list[dict[str, Any]] = []
        exact_count = 0
        for st in stations:
            copy = dict(st)
            feed = by_uid.get(st.get("uid"))
            if feed:
                iaqi = feed.get("iaqi") or {}
                pm_raw = _extract_iaqi_float(iaqi, "pm25")
                if pm_raw is not None and 0.0 <= pm_raw <= 500.0:
                    exact_pm = invert_us_epa_sub_index("pm2_5", pm_raw)
                    if exact_pm is not None:
                        copy["est_pm25_ug_m3"] = exact_pm
                        copy["exact_pm25"] = True
                        exact_count += 1
                no2_raw = _extract_iaqi_float(iaqi, "no2")
                if no2_raw is not None and 0.0 <= no2_raw <= 500.0:
                    copy["est_no2_ug_m3"] = invert_us_epa_sub_index("no2", no2_raw)
            enriched.append(copy)
        return enriched, exact_count

    async def get_nearest_station(self, lat: float, lon: float) -> dict[str, Any] | None:
        """Return nearest physical monitoring station within `max_distance_km` (<= 24h old).

        When WAQI's `geo:` feed skips locally delayed stations (returning a faraway city),
        falls back to querying nearby station UIDs from `map/bounds` so real city monitors
        stay usable with their exact observation timestamp.
        """
        if not self.configured:
            return None

        cache_key = f"waqi:{round(lat, 3)}:{round(lon, 3)}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached if cached != "__NONE__" else None

        async with self._key_lock(cache_key):
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached if cached != "__NONE__" else None

            url = f"{self.base_url}/feed/geo:{lat:.4f};{lon:.4f}/"
            try:
                client = self._get_client()
                resp = await client.get(url, params={"token": self.token})
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:
                logger.warning("WAQI lookup failed (%s); falling back to Open-Meteo.", type(exc).__name__)
                stale = self.cache.get(cache_key, allow_stale=True)
                if stale is not None and stale != "__NONE__":
                    return stale
                return None

            if payload.get("status") == "ok" and isinstance(payload.get("data"), dict):
                parsed = self._parse_feed_data(lat, lon, payload["data"], max_age_hours=24.0)
                if parsed is not None:
                    self.cache.set(cache_key, parsed)
                    return parsed

            # Fallback: look up nearest station UID inside +/-0.2 deg when geo: skipped delayed stations.
            raw_bounds = await self._fetch_raw_bounds(lat - 0.2, lon - 0.2, lat + 0.2, lon + 0.2)
            nearby = sorted(
                (
                    (_haversine_km(lat, lon, float(s["lat"]), float(s["lon"])), s["uid"])
                    for s in raw_bounds
                    if s.get("lat") is not None and s.get("lon") is not None and s.get("uid") is not None
                ),
                key=lambda item: item[0],
            )
            candidates = [(d, uid) for d, uid in nearby[:3] if d <= self.max_distance_km]
            if candidates:
                feeds = await asyncio.gather(*(self._fetch_feed_by_uid(uid) for _, uid in candidates))
                for feed_data in feeds:
                    if feed_data is not None:
                        parsed = self._parse_feed_data(lat, lon, feed_data, max_age_hours=24.0)
                        if parsed is not None:
                            logger.info(
                                "WAQI geo: jumped far; recovered nearby station '%s' (%.1f km, %s).",
                                parsed["station_name"],
                                parsed["distance_km"],
                                parsed["observed_at"],
                            )
                            self.cache.set(cache_key, parsed, ttl_seconds=300)
                            return parsed

            logger.info("No active/recent WAQI station within %.1f km; using Open-Meteo.", self.max_distance_km)
            self.cache.set(cache_key, "__NONE__", ttl_seconds=120)
            return None

    async def _fetch_raw_bounds(
        self,
        lat_min: float,
        lon_min: float,
        lat_max: float,
        lon_max: float,
    ) -> list[dict[str, Any]]:
        latlng = f"{lat_min:.4f},{lon_min:.4f},{lat_max:.4f},{lon_max:.4f}"
        try:
            client = self._get_client()
            resp = await client.get(f"{self.base_url}/map/bounds/", params={"latlng": latlng, "token": self.token})
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") == "ok" and isinstance(payload.get("data"), list):
                return list(payload["data"])
        except Exception as exc:
            logger.warning("WAQI raw bounds lookup failed (%s).", type(exc).__name__)
        return []

    async def get_stations_in_bounds(
        self,
        lat_min: float,
        lon_min: float,
        lat_max: float,
        lon_max: float,
        allow_uid_fallback: bool = True,
        max_delayed_hours: float = 72.0,
    ) -> list[dict[str, Any]]:
        """Fetch physical stations inside a bounding box via WAQI `map/bounds`.

        When WAQI's `map/bounds` masks delayed city feeds as `"-"` (even though the
        AQICN maplet still renders them), falls back to querying those individual `@uid`
        feeds concurrently and flags readings older than 2 hours with `is_delayed=True`.
        """
        if not self.configured:
            return []

        latlng = f"{lat_min:.4f},{lon_min:.4f},{lat_max:.4f},{lon_max:.4f}"
        cache_key = f"waqi_bounds:{latlng}:{int(allow_uid_fallback)}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        async with self._key_lock(cache_key):
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            url = f"{self.base_url}/map/bounds/"
            try:
                client = self._get_client()
                resp = await client.get(url, params={"latlng": latlng, "token": self.token})
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:
                logger.warning("WAQI bounds lookup failed (%s); falling back.", type(exc).__name__)
                stale = self.cache.get(cache_key, allow_stale=True)
                return stale if stale is not None else []

            if payload.get("status") != "ok" or not isinstance(payload.get("data"), list):
                return []

            raw_items = payload["data"]
            stations: list[dict[str, Any]] = []
            for item in raw_items:
                raw_aqi = item.get("aqi")
                try:
                    us_aqi = int(float(raw_aqi))
                except (TypeError, ValueError):
                    continue
                if not (0 <= us_aqi <= 500):
                    continue
                lat = item.get("lat")
                lon = item.get("lon")
                if lat is None or lon is None:
                    continue
                name = str((item.get("station") or {}).get("name") or f"Station {item.get('uid', '')}")
                est_pm25 = invert_us_epa_sub_index("pm2_5", float(us_aqi))
                stations.append(
                    {
                        "uid": item.get("uid"),
                        "name": name,
                        "latitude": round(float(lat), 5),
                        "longitude": round(float(lon), 5),
                        "us_aqi": us_aqi,
                        "est_pm25_ug_m3": est_pm25,
                        "observed_at": None,
                        "age_hours": None,
                        "is_delayed": False,
                    }
                )

            # Recover city-scale feeds whose map/bounds entries show "-" (keeps leaderboard synced with maplet).
            if not stations and allow_uid_fallback and raw_items:
                uid_items = [it for it in raw_items if it.get("uid") is not None][:20]
                now_ts = datetime.now(timezone.utc).timestamp()
                feeds = await asyncio.gather(*(self._fetch_feed_by_uid(it["uid"]) for it in uid_items))
                for it, feed_data in zip(uid_items, feeds):
                    if not feed_data:
                        continue
                    try:
                        us_aqi = int(float(feed_data.get("aqi")))
                    except (TypeError, ValueError):
                        continue
                    if not (0 <= us_aqi <= 500):
                        continue
                    time_info = feed_data.get("time") or {}
                    ts_unix = time_info.get("v")
                    age_hours: float | None = None
                    if isinstance(ts_unix, (int, float)):
                        age_hours = round((now_ts - float(ts_unix)) / 3600.0, 1)
                        if age_hours > max_delayed_hours:
                            continue
                    city = feed_data.get("city") or {}
                    geo = city.get("geo")
                    st_lat = float(geo[0]) if isinstance(geo, list) and len(geo) == 2 else float(it.get("lat", 0.0))
                    st_lon = float(geo[1]) if isinstance(geo, list) and len(geo) == 2 else float(it.get("lon", 0.0))
                    name = str(city.get("name") or (it.get("station") or {}).get("name") or f"Station {it.get('uid', '')}")
                    observed_at = str(time_info.get("iso") or time_info.get("s") or "") or None
                    est_pm25 = invert_us_epa_sub_index("pm2_5", float(us_aqi))
                    stations.append(
                        {
                            "uid": it.get("uid"),
                            "name": name,
                            "latitude": round(st_lat, 5),
                            "longitude": round(st_lon, 5),
                            "us_aqi": us_aqi,
                            "est_pm25_ug_m3": est_pm25,
                            "observed_at": observed_at,
                            "age_hours": age_hours,
                            "is_delayed": bool(age_hours is not None and age_hours > 2.0),
                        }
                    )

            # Cache non-empty results for 10 min; empty responses briefly (15s) for fast recovery.
            self.cache.set(cache_key, stations, ttl_seconds=600 if stations else 15)
            return stations

    async def get_india_stations(self) -> list[dict[str, Any]]:
        """Sweep 8 major Indian city boxes + broad India bounds concurrently for rich rankings."""
        if not self.configured:
            return []
        cache_key = "waqi_india_sweep"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        async with self._key_lock(cache_key):
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            city_tasks = [
                self.get_stations_in_bounds(*box, allow_uid_fallback=False)
                for box in INDIA_CITY_BOUNDS
            ]
            broad_task = self.get_stations_in_bounds(6.5, 68.0, 35.5, 97.5, allow_uid_fallback=False)
            results = await asyncio.gather(*city_tasks, broad_task, return_exceptions=True)

            merged: list[dict[str, Any]] = []
            seen: set[str] = set()
            for idx, res in enumerate(results):
                if isinstance(res, Exception) or not isinstance(res, list):
                    continue
                is_broad = idx == len(results) - 1
                for st in res:
                    # Exclude Nepal/Tibet spillover from the broad bounding box while keeping all 8 city boxes.
                    if is_broad and "india" not in st["name"].lower():
                        continue
                    key = str(st.get("uid") or st["name"].strip().lower())
                    name_key = st["name"].strip().lower()
                    if key in seen or name_key in seen:
                        continue
                    seen.add(key)
                    seen.add(name_key)
                    merged.append(st)

            self.cache.set(cache_key, merged, ttl_seconds=600 if merged else 15)
            return merged

    async def get_world_stations(self) -> list[dict[str, Any]]:
        """Sweep 9 global macro-regions concurrently (~3,100+ unique live WAQI stations)."""
        if not self.configured:
            return []
        cache_key = "waqi_world_sweep"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        async with self._key_lock(cache_key):
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            tasks = [
                self.get_stations_in_bounds(*box, allow_uid_fallback=False)
                for box in WORLD_REGION_BOUNDS
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            merged: list[dict[str, Any]] = []
            seen_uid: set[str] = set()
            seen_name: set[str] = set()
            for res in results:
                if isinstance(res, Exception) or not isinstance(res, list):
                    continue
                for st in res:
                    uid_key = str(st["uid"]) if st.get("uid") is not None else ""
                    name_key = st["name"].strip().lower()
                    if (uid_key and uid_key in seen_uid) or name_key in seen_name:
                        continue
                    if uid_key:
                        seen_uid.add(uid_key)
                    seen_name.add(name_key)
                    merged.append(st)

            self.cache.set(cache_key, merged, ttl_seconds=600 if merged else 15)
            return merged


def idw_interpolate_field(
    lat: float,
    lon: float,
    stations: list[dict[str, Any]],
    field: str = "est_pm25_ug_m3",
    power: float = 2.0,
    max_neighbors: int = 6,
) -> float | None:
    """Inverse-distance-weighted estimate for any pollutant field across WAQI stations."""
    valid = [s for s in stations if s.get(field) is not None]
    if not valid:
        return None

    ranked = sorted(
        ((_haversine_km(lat, lon, float(s["latitude"]), float(s["longitude"])), float(s[field])) for s in valid),
        key=lambda item: item[0],
    )[:max_neighbors]

    if ranked[0][0] < 0.05:
        return round(ranked[0][1], 2)

    eps = 0.05  # Avoid singular weights right beside a station pin.
    num = 0.0
    den = 0.0
    for dist_km, val in ranked:
        w = 1.0 / ((dist_km + eps) ** power)
        num += w * val
        den += w
    return round(num / den, 2) if den > 0 else None


def idw_interpolate_pm25(
    lat: float,
    lon: float,
    stations: list[dict[str, Any]],
    power: float = 2.0,
    max_neighbors: int = 6,
) -> float | None:
    """Inverse-distance-weighted PM2.5 (µg/m³) estimate from live physical WAQI stations."""
    return idw_interpolate_field(lat, lon, stations, field="est_pm25_ug_m3", power=power, max_neighbors=max_neighbors)


def _extract_iaqi_float(iaqi: dict[str, Any], key: str) -> float | None:
    entry = iaqi.get(key)
    if isinstance(entry, dict) and entry.get("v") is not None:
        try:
            return round(float(entry["v"]), 2)
        except (TypeError, ValueError):
            return None
    return None
