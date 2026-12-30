"""Async Open-Meteo client with in-memory TTL caching and stale-cache fallback."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Any, AsyncIterator

import httpx
import numpy as np

from backend.config import (
    CACHE_TTL_SECONDS,
    HTTP_TIMEOUT_SECONDS,
    NOMINATIM_USER_AGENT,
    OPEN_METEO_AQ_URL,
    OPEN_METEO_FORECAST_WEATHER_URL,
    POLLUTANTS,
    TIMEZONE,
)

logger = logging.getLogger("miasma.open_meteo")

AQ_VARS = "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,ozone"
WX_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure"
METNO_FORECAST_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
IST_TZ = timezone(timedelta(hours=5, minutes=30))
# Shared free cloud IPs (e.g. Render Free) hit Open-Meteo per-IP quotas easily; cache 30 min minimum.
EFFECTIVE_TTL_SECONDS = max(CACHE_TTL_SECONDS, 1800)


class UpstreamAPIError(RuntimeError):
    """Raised when an external telemetry provider fails with no usable cache."""


class TTLCache:
    """Thread-safe in-memory cache supporting stale-value fallback on outages."""

    def __init__(self, ttl_seconds: int = CACHE_TTL_SECONDS, max_entries: int = 512):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._store: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str, allow_stale: bool = False) -> Any | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now <= expires_at or allow_stale:
                return value
            return None

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        with self._lock:
            if len(self._store) >= self.max_entries:
                oldest_key = min(self._store, key=lambda k: self._store[k][0])
                self._store.pop(oldest_key, None)
            self._store[key] = (time.monotonic() + ttl, value)


def _round_coord(val: float, decimals: int = 3) -> float:
    return round(float(val), decimals)


def _circular_mean(values: list[float]) -> float:
    clean = [v for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return float("nan")
    rads = [math.radians(v % 360.0) for v in clean]
    return math.degrees(math.atan2(sum(math.sin(r) for r in rads), sum(math.cos(r) for r in rads))) % 360.0


def _mean_safe(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(sum(clean) / len(clean)) if clean else None


class OpenMeteoClient:
    """Async client for Open-Meteo live/historical air quality and 7-day weather forecasts."""

    def __init__(self, ttl_seconds: int = EFFECTIVE_TTL_SECONDS, timeout: float = HTTP_TIMEOUT_SECONDS):
        self.cache = TTLCache(ttl_seconds=ttl_seconds)
        self.timeout = timeout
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

    async def _get_json(self, url: str, params: dict[str, Any], cache_key: str) -> Any:
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached
        # Deduplicate concurrent requests for the same location (e.g. /current + /hourly + /forecast).
        async with self._key_lock(cache_key):
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    client = self._get_client()
                    resp = await client.get(url, params=params)
                    resp.raise_for_status()
                    payload = resp.json()
                    self.cache.set(cache_key, payload)
                    return payload
                except httpx.HTTPStatusError as exc:
                    last_exc = exc
                    status = exc.response.status_code
                    if status == 429:
                        retry_after_raw = exc.response.headers.get("Retry-After", "").strip()
                        try:
                            retry_after = float(retry_after_raw)
                        except ValueError:
                            retry_after = 999.0
                        # Skip pointless short retries on hard 429 limits so fallback providers kick in fast.
                        if attempt == 0 and 0 < retry_after <= 3.0:
                            await asyncio.sleep(retry_after)
                            continue
                        break
                    if attempt == 0 and status >= 500:
                        await asyncio.sleep(0.5)
                        continue
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt == 0:
                        await asyncio.sleep(0.35)
            stale = self.cache.get(cache_key, allow_stale=True)
            if stale is not None:
                logger.warning("Open-Meteo request failed (%s); returning stale cached data.", type(last_exc).__name__)
                return stale
            if isinstance(last_exc, httpx.HTTPStatusError):
                status = last_exc.response.status_code
                reason = "rate limited" if status == 429 else f"HTTP {status}"
                raise UpstreamAPIError(f"Open-Meteo temporarily unavailable ({reason}).") from last_exc
            raise UpstreamAPIError(f"Open-Meteo request failed ({type(last_exc).__name__}).") from last_exc

    async def get_live_and_recent_aq(self, lat: float, lon: float) -> dict[str, Any]:
        """Fetch live Day-0 pollutant concentrations and last 7 daily averages."""
        rlat, rlon = _round_coord(lat), _round_coord(lon)
        cache_key = f"aq:{rlat}:{rlon}"
        payload = await self._get_json(
            OPEN_METEO_AQ_URL,
            {
                "latitude": lat,
                "longitude": lon,
                "current": AQ_VARS,
                "hourly": AQ_VARS,
                "past_days": 7,
                "forecast_days": 2,
                "timezone": TIMEZONE,
            },
            cache_key,
        )

        cur_raw = payload.get("current", {})
        current_pollutants = {
            "pm2_5": _safe_nonneg(cur_raw.get("pm2_5")),
            "pm10": _safe_nonneg(cur_raw.get("pm10")),
            "no2": _safe_nonneg(cur_raw.get("nitrogen_dioxide")),
            "so2": _safe_nonneg(cur_raw.get("sulphur_dioxide")),
            "o3": _safe_nonneg(cur_raw.get("ozone")),
        }

        hourly = payload.get("hourly", {})
        times: list[str] = hourly.get("time", [])
        key_map = {
            "pm2_5": "pm2_5",
            "pm10": "pm10",
            "no2": "nitrogen_dioxide",
            "so2": "sulphur_dioxide",
            "o3": "ozone",
        }
        buckets: dict[str, dict[str, list[float | None]]] = {}
        o3_series: list[tuple[str, float | None]] = []

        for idx, ts in enumerate(times):
            day = ts[:10]
            day_map = buckets.setdefault(day, {p: [] for p in POLLUTANTS})
            for p, om_key in key_map.items():
                arr = hourly.get(om_key, [])
                val = arr[idx] if idx < len(arr) else None
                day_map[p].append(val)
            o3_arr = hourly.get("ozone", [])
            o3_series.append((day, o3_arr[idx] if idx < len(o3_arr) else None))

        # Compute daily max 8-hour rolling mean for O3 (matches CPCB NAQI O3 8h metric)
        o3_max8h_by_day: dict[str, float] = {}
        for idx, (day, _) in enumerate(o3_series):
            win = [v for _, v in o3_series[max(0, idx - 7) : idx + 1] if v is not None]
            if len(win) >= 4:
                avg8 = sum(win) / len(win)
                if day not in o3_max8h_by_day or avg8 > o3_max8h_by_day[day]:
                    o3_max8h_by_day[day] = float(avg8)

        daily_by_date: dict[str, dict[str, float | None]] = {}
        for day in sorted(buckets):
            daily_by_date[day] = {p: _mean_safe(buckets[day][p]) for p in POLLUTANTS}

        sorted_days = sorted(daily_by_date)
        current_time = str(cur_raw.get("time", ""))
        today_str = current_time[:10] if len(current_time) >= 10 else (sorted_days[-1] if sorted_days else date.today().isoformat())

        # Build lag arrays ordered [lag0 (today), lag1, ..., lag6]
        hist_days = [d for d in sorted_days if d <= today_str]
        if not hist_days:
            hist_days = sorted_days

        recent_by_lag: dict[str, list[float]] = {}
        for p in POLLUTANTS:
            lags: list[float] = []
            # Seed lag0 with today's 24h daily mean so it matches the daily-mean training distribution
            # (avoiding peak-afternoon spikes like O3 biasing t+1..t+7). Day 0 UI still shows live `current`.
            today_mean = daily_by_date[hist_days[-1]].get(p) if hist_days else None
            if today_mean is not None:
                lags.append(float(today_mean))
            elif current_pollutants.get(p) is not None:
                lags.append(float(current_pollutants[p]))  # type: ignore[arg-type]

            for d in reversed(hist_days[:-1]):
                val = daily_by_date[d].get(p)
                if val is not None:
                    lags.append(float(val))
                if len(lags) == 7:
                    break
            if not lags:
                lags = [0.0]
            while len(lags) < 7:
                lags.append(lags[-1])
            recent_by_lag[p] = lags[:7]

        # Backfill missing current values from today's daily mean if API left one null
        for p in POLLUTANTS:
            if current_pollutants[p] is None and hist_days:
                fallback = daily_by_date[hist_days[-1]].get(p)
                if fallback is not None:
                    current_pollutants[p] = round(float(fallback), 2)

        # Build rolling 24-hour window starting at the current observed hour (for 24h hourly chart).
        cur_hour_prefix = current_time[:13] if len(current_time) >= 13 else ""
        start_idx = 0
        if cur_hour_prefix:
            for idx, ts in enumerate(times):
                if ts[:13] >= cur_hour_prefix:
                    start_idx = idx
                    break
        hourly_24h: list[dict[str, Any]] = []
        for idx in range(start_idx, min(start_idx + 24, len(times))):
            ts = times[idx]
            poll_row = {
                p: _safe_nonneg((hourly.get(om_k) or [None])[idx] if idx < len(hourly.get(om_k) or []) else None)
                for p, om_k in key_map.items()
            }
            hourly_24h.append({"time": ts, "raw_pollutants_ug_m3": poll_row})

        return {
            "observed_at": current_time or today_str,
            "origin_date": today_str,
            "current": current_pollutants,
            "o3_max8h_today": o3_max8h_by_day.get(today_str, current_pollutants.get("o3")),
            "daily_by_date": daily_by_date,
            "recent_by_lag": recent_by_lag,
            "hourly_24h": hourly_24h,
        }

    async def _fetch_metno_weather(self, lat: float, lon: float) -> dict[str, Any]:
        """Independent keyless backup weather provider (MET Norway Locationforecast 2.0)."""
        client = self._get_client()
        resp = await client.get(
            METNO_FORECAST_URL,
            params={"lat": round(float(lat), 4), "lon": round(float(lon), 4)},
            headers={"User-Agent": NOMINATIM_USER_AGENT},
        )
        resp.raise_for_status()
        payload = resp.json()
        timeseries = (payload.get("properties") or {}).get("timeseries") or []
        if not timeseries:
            raise UpstreamAPIError("MET Norway backup returned empty timeseries.")

        buckets: dict[str, dict[str, list[float | None]]] = {}
        current_weather: dict[str, float | None] | None = None
        for entry in timeseries:
            ts_raw = str(entry.get("time") or "")
            details = ((entry.get("data") or {}).get("instant") or {}).get("details") or {}
            at = _safe_float(details.get("air_temperature"))
            rh = _safe_float(details.get("relative_humidity"))
            ws = _safe_float(details.get("wind_speed"))
            wd = _safe_float(details.get("wind_from_direction"))
            bp = _safe_float(details.get("air_pressure_at_sea_level"))
            if current_weather is None:
                current_weather = {"at": at, "rh": rh, "ws": ws, "wd": wd, "bp": bp}
            try:
                dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).astimezone(IST_TZ)
                day = dt.date().isoformat()
            except ValueError:
                continue
            dm = buckets.setdefault(day, {"at": [], "rh": [], "ws": [], "wd": [], "bp": []})
            dm["at"].append(at)
            dm["rh"].append(rh)
            dm["ws"].append(ws)
            dm["wd"].append(wd)
            dm["bp"].append(bp)

        if current_weather is None:
            current_weather = {"at": None, "rh": None, "ws": None, "wd": None, "bp": None}

        daily_by_date: dict[str, dict[str, float]] = {}
        for day, dm in sorted(buckets.items()):
            wd_clean = [float(v) for v in dm["wd"] if v is not None]
            at_m = _mean_safe(dm["at"])
            rh_m = _mean_safe(dm["rh"])
            ws_m = _mean_safe(dm["ws"])
            bp_m = _mean_safe(dm["bp"])
            daily_by_date[day] = {
                "at": float(at_m if at_m is not None else 27.0),
                "rh": float(rh_m if rh_m is not None else 65.0),
                "ws": float(ws_m if ws_m is not None else 2.0),
                "wd": float(_circular_mean(wd_clean)) if wd_clean else 270.0,
                "bp": float(bp_m if bp_m is not None else 1010.0),
            }

        logger.info("Served weather forecast from MET Norway backup (Open-Meteo unavailable).")
        return {"current": current_weather, "daily_by_date": daily_by_date}

    async def get_weather_context(self, lat: float, lon: float) -> dict[str, Any]:
        """Fetch live + 7-day weather (Open-Meteo primary, MET Norway keyless backup on 429/outage)."""
        rlat, rlon = _round_coord(lat), _round_coord(lon)
        parsed_key = f"wx_ctx:{rlat}:{rlon}"
        cached_parsed = self.cache.get(parsed_key)
        if cached_parsed is not None:
            return cached_parsed

        cache_key = f"wx:{rlat}:{rlon}"
        try:
            payload = await self._get_json(
                OPEN_METEO_FORECAST_WEATHER_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "current": WX_VARS,
                    "hourly": WX_VARS,
                    "forecast_days": 8,
                    "wind_speed_unit": "ms",
                    "timezone": TIMEZONE,
                },
                cache_key,
            )
        except UpstreamAPIError as om_exc:
            logger.warning("%s Trying MET Norway backup weather provider.", om_exc)
            try:
                backup_result = await self._fetch_metno_weather(lat, lon)
                self.cache.set(parsed_key, backup_result)
                return backup_result
            except Exception as met_exc:
                stale_parsed = self.cache.get(parsed_key, allow_stale=True)
                if stale_parsed is not None:
                    logger.warning("MET Norway backup failed (%s); returning stale weather.", type(met_exc).__name__)
                    return stale_parsed
                raise om_exc from met_exc

        cur = payload.get("current", {})
        current_weather = {
            "at": _safe_float(cur.get("temperature_2m")),
            "rh": _safe_float(cur.get("relative_humidity_2m")),
            "ws": _safe_float(cur.get("wind_speed_10m")),
            "wd": _safe_float(cur.get("wind_direction_10m")),
            "bp": _safe_float(cur.get("surface_pressure")),
        }

        hourly = payload.get("hourly", {})
        times: list[str] = hourly.get("time", [])
        wx_map = {
            "at": "temperature_2m",
            "rh": "relative_humidity_2m",
            "ws": "wind_speed_10m",
            "wd": "wind_direction_10m",
            "bp": "surface_pressure",
        }
        buckets: dict[str, dict[str, list[float | None]]] = {}
        for idx, ts in enumerate(times):
            day = ts[:10]
            dm = buckets.setdefault(day, {k: [] for k in wx_map})
            for short, om_key in wx_map.items():
                arr = hourly.get(om_key, [])
                dm[short].append(arr[idx] if idx < len(arr) else None)

        daily_by_date: dict[str, dict[str, float]] = {}
        for day, dm in sorted(buckets.items()):
            wd_clean = [float(v) for v in dm["wd"] if v is not None]
            at_m = _mean_safe(dm["at"])
            rh_m = _mean_safe(dm["rh"])
            ws_m = _mean_safe(dm["ws"])
            bp_m = _mean_safe(dm["bp"])
            daily_by_date[day] = {
                "at": float(at_m if at_m is not None else 27.0),
                "rh": float(rh_m if rh_m is not None else 65.0),
                "ws": float(ws_m if ws_m is not None else 2.0),
                "wd": float(_circular_mean(wd_clean)) if wd_clean else 270.0,
                "bp": float(bp_m if bp_m is not None else 1010.0),
            }

        # Ensure future 7 days always resolve gracefully
        if not daily_by_date:
            today = date.today()
            for off in range(0, 8):
                daily_by_date[(today + timedelta(days=off)).isoformat()] = {
                    k: float(v) if v is not None else 0.0 for k, v in current_weather.items()
                }

        result = {"current": current_weather, "daily_by_date": daily_by_date}
        self.cache.set(parsed_key, result)
        return result

    async def get_batch_pm25(self, points: list[tuple[float, float]]) -> list[float | None]:
        """Fetch current PM2.5 (µg/m³) for multiple route coordinates in a single HTTP call."""
        if not points:
            return []
        lats = ",".join(f"{lat:.4f}" for lat, _ in points)
        lons = ",".join(f"{lon:.4f}" for _, lon in points)
        cache_key = f"batch_pm25:{lats}:{lons}"
        payload = await self._get_json(
            OPEN_METEO_AQ_URL,
            {
                "latitude": lats,
                "longitude": lons,
                "current": "pm2_5",
                "timezone": TIMEZONE,
            },
            cache_key,
        )
        items = payload if isinstance(payload, list) else [payload]
        results: list[float | None] = []
        for item in items:
            cur = item.get("current", {}) if isinstance(item, dict) else {}
            results.append(_safe_nonneg(cur.get("pm2_5")))
        while len(results) < len(points):
            results.append(results[-1] if results else None)
        return results[: len(points)]


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, 2) if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_nonneg(val: Any) -> float | None:
    f = _safe_float(val)
    return max(0.0, f) if f is not None else None
