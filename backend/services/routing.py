"""CleanPath routing engine: Nominatim geocoding, dedicated foot/bike/car OSRM profiles,
arc-length PM2.5/NO2 sampling, corridor road-class weighting, and best departure window.
"""

from __future__ import annotations

import asyncio
import logging
import math
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx

from backend.config import (
    GEOCODE_CACHE_TTL_SECONDS,
    HTTP_TIMEOUT_SECONDS,
    MODE_VENTILATION_RATES_M3_HR,
    NOMINATIM_BASE_URL,
    NOMINATIM_USER_AGENT,
    OSRM_BASE_URL,
    OSRM_BIKE_BASE_URL,
    OSRM_FOOT_BASE_URL,
    ROUTE_CACHE_TTL_SECONDS,
)
from backend.services.open_meteo import OpenMeteoClient, TTLCache, UpstreamAPIError
from backend.services.waqi import WAQIClient, idw_interpolate_field, idw_interpolate_pm25

logger = logging.getLogger("miasma.routing")
PHOTON_GEOCODE_URL = "https://photon.komoot.io/api/"
OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"

_HIGH_EMISSION_TOKENS: tuple[str, ...] = (
    "expressway",
    "highway",
    "flyover",
    "freeway",
    "link road",
    "ring road",
    "bypass",
    "western express",
    "eastern express",
    "national highway",
    "state highway",
    "nh ",
    "nh-",
    "sh ",
    "sh-",
)
_GREEN_CALM_TOKENS: tuple[str, ...] = (
    "park",
    "garden",
    "promenade",
    "trail",
    "footpath",
    "cycle",
    "boardwalk",
    "waterfront",
    "sea face",
    "beach",
    "forest",
    "sanctuary",
    "lake",
    "greenway",
)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def compute_offset_waypoint(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    offset_km: float = 0.6,
    side: int = 1,
) -> tuple[float, float]:
    """Compute a perpendicular midpoint offset waypoint `(lat, lon)` for parallel route search."""
    mid_lat = (start_lat + end_lat) / 2.0
    mid_lon = (start_lon + end_lon) / 2.0

    cos_lat = max(0.1, math.cos(math.radians(mid_lat)))
    dx = (end_lon - start_lon) * cos_lat * 111.32
    dy = (end_lat - start_lat) * 110.57
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return mid_lat, mid_lon

    px = (-dy / norm) * side * offset_km
    py = (dx / norm) * side * offset_km
    new_lat = mid_lat + (py / 110.57)
    new_lon = mid_lon + (px / (111.32 * cos_lat))
    return round(new_lat, 6), round(new_lon, 6)


def sample_polyline(coords_lon_lat: list[list[float]], max_points: int = 8) -> list[tuple[float, float]]:
    """Sample `(lat, lon)` points evenly by **cumulative arc-length distance** (exact endpoints kept)."""
    if not coords_lon_lat:
        return []
    if len(coords_lon_lat) == 1 or max_points <= 1:
        return [(float(coords_lon_lat[0][1]), float(coords_lon_lat[0][0]))]

    cum_km: list[float] = [0.0]
    for i in range(1, len(coords_lon_lat)):
        prev_pt = coords_lon_lat[i - 1]
        cur_pt = coords_lon_lat[i]
        cum_km.append(cum_km[-1] + haversine_km(prev_pt[1], prev_pt[0], cur_pt[1], cur_pt[0]))

    total_km = cum_km[-1]
    if total_km < 1e-6:
        return [(float(coords_lon_lat[0][1]), float(coords_lon_lat[0][0]))]

    samples: list[tuple[float, float]] = []
    seg_idx = 0
    for k in range(max_points):
        if k == 0:
            samples.append((float(coords_lon_lat[0][1]), float(coords_lon_lat[0][0])))
            continue
        if k == max_points - 1:
            samples.append((float(coords_lon_lat[-1][1]), float(coords_lon_lat[-1][0])))
            continue
        target = total_km * (k / (max_points - 1))
        while seg_idx < len(cum_km) - 2 and cum_km[seg_idx + 1] < target:
            seg_idx += 1
        d0, d1 = cum_km[seg_idx], cum_km[seg_idx + 1]
        frac = (target - d0) / (d1 - d0) if d1 > d0 else 0.0
        a, b = coords_lon_lat[seg_idx], coords_lon_lat[seg_idx + 1]
        lat = float(a[1]) + (float(b[1]) - float(a[1])) * frac
        lon = float(a[0]) + (float(b[0]) - float(a[0])) * frac
        samples.append((lat, lon))
    return samples


def compute_corridor_exposure_factor(route: dict[str, Any]) -> tuple[float, float]:
    """Estimate a transparent road-class micro-exposure factor from OSRM `legs[].steps[]`.

    Returns `(factor, highway_pct)` where `factor` is clamped to `[0.92, 1.15]`:
      - Expressways/highways/flyovers nudge exposure upward (`+0.12` distance-weighted)
      - Parks/promenades/footpaths/cycleways nudge exposure downward (`-0.08` distance-weighted)
    """
    legs = route.get("legs") or []
    total_dist = 0.0
    highway_dist = 0.0
    green_dist = 0.0

    for leg in legs:
        for step in leg.get("steps") or []:
            dist = float(step.get("distance") or 0.0)
            if dist <= 0.0:
                continue
            total_dist += dist
            label = f"{step.get('name') or ''} {step.get('ref') or ''}".lower()
            ref_val = str(step.get("ref") or "").strip().lower()
            is_hw = any(tok in label for tok in _HIGH_EMISSION_TOKENS) or ref_val.startswith(("nh", "sh", "ne"))
            is_green = any(tok in label for tok in _GREEN_CALM_TOKENS)
            if is_hw:
                highway_dist += dist
            elif is_green:
                green_dist += dist

    if total_dist <= 0.0:
        return 1.0, 0.0
    hw_share = highway_dist / total_dist
    green_share = green_dist / total_dist
    factor = max(0.92, min(1.15, 1.0 + 0.12 * hw_share - 0.08 * green_share))
    return round(factor, 3), round(hw_share * 100.0, 1)


def compute_exposure_ug(avg_pm25_ug_m3: float, duration_min: float, mode: str) -> float:
    """Estimate inhaled PM2.5 mass (µg) = concentration × duration (hr) × ventilation rate (m³/hr)."""
    rate = MODE_VENTILATION_RATES_M3_HR.get(mode, MODE_VENTILATION_RATES_M3_HR["walking"])
    duration_hr = max(0.0, float(duration_min)) / 60.0
    return round(max(0.0, float(avg_pm25_ug_m3)) * duration_hr * rate, 2)


def routes_are_distinct(route_a: dict[str, Any], route_b: dict[str, Any]) -> bool:
    """Return True if two OSRM routes differ materially in distance, duration, or geometry."""
    dist_diff = abs(float(route_a["distance"]) - float(route_b["distance"]))
    coords_a = route_a.get("geometry", {}).get("coordinates", [])
    coords_b = route_b.get("geometry", {}).get("coordinates", [])
    if dist_diff > 150.0 or abs(len(coords_a) - len(coords_b)) > 8:
        return True
    if coords_a and coords_b:
        mid_a = coords_a[len(coords_a) // 2]
        mid_b = coords_b[len(coords_b) // 2]
        return haversine_km(mid_a[1], mid_a[0], mid_b[1], mid_b[0]) > 0.12
    return False


def _hour_label_from_iso(ts: str) -> str:
    hh = int(ts[11:13]) if len(ts) >= 13 and ts[11:13].isdigit() else 0
    suffix = "AM" if hh < 12 else "PM"
    hr12 = hh % 12 or 12
    return f"{hr12} {suffix}"


def _build_best_departure(
    aq_ctx: dict[str, Any] | None,
    route_pm25: float | None = None,
    route_inhaled_ug: float | None = None,
    anchored_to_waqi: bool = False,
) -> dict[str, Any] | None:
    if not aq_ctx:
        return None
    hourly = aq_ctx.get("hourly_24h") or []
    window = hourly[:13]  # current hour + next 12 hours
    if len(window) < 2:
        return None
    cur_cams = (window[0].get("raw_pollutants_ug_m3") or {}).get("pm2_5")
    if cur_cams is None or float(cur_cams) <= 0:
        return None

    best_idx = 0
    best_cams = float(cur_cams)
    for idx, item in enumerate(window):
        val = (item.get("raw_pollutants_ug_m3") or {}).get("pm2_5")
        if val is not None and float(val) < best_cams:
            best_cams = float(val)
            best_idx = idx

    ratio = max(0.0, best_cams / float(cur_cams))
    saving_pct = round(max(0.0, (1.0 - ratio) * 100.0), 1)
    best_ts = str(window[best_idx].get("time") or "")
    best_lbl = _hour_label_from_iso(best_ts)

    # Anchor CAMS relative hourly trend onto the active route's live PM2.5 & inhaled dose!
    base_pm = float(route_pm25) if route_pm25 is not None and route_pm25 > 0 else float(cur_cams)
    proj_pm = round(base_pm * ratio, 1)
    cur_dose = round(float(route_inhaled_ug), 2) if route_inhaled_ug is not None else None
    proj_dose = round(cur_dose * ratio, 2) if cur_dose is not None else None

    hourly_window_out: list[dict[str, Any]] = []
    for idx, item in enumerate(window):
        ts_i = str(item.get("time") or "")
        raw_v = (item.get("raw_pollutants_ug_m3") or {}).get("pm2_5")
        scaled_pm = round(base_pm * (max(0.0, float(raw_v)) / float(cur_cams)), 1) if raw_v is not None else round(base_pm, 1)
        hourly_window_out.append(
            {
                "hour_label": _hour_label_from_iso(ts_i),
                "time": ts_i,
                "pm25_ug_m3": scaled_pm,
                "is_best": idx == best_idx,
            }
        )

    if best_idx == 0 or saving_pct < 3.0:
        now_lbl = _hour_label_from_iso(str(window[0].get("time") or ""))
        summary = f"Leave now ({now_lbl}) — already near the lowest PM2.5 window over the next 12 hours (~{base_pm:.0f} µg/m³)."
    elif cur_dose is not None and proj_dose is not None:
        summary = (
            f"Waiting until {best_lbl} (+{best_idx}h) lowers this route by ~{saving_pct:.0f}% "
            f"({base_pm:.0f} → {proj_pm:.0f} µg/m³ · {cur_dose:.0f} → {proj_dose:.0f} µg inhaled)."
        )
    else:
        summary = f"Waiting until {best_lbl} (+{best_idx}h) could lower ambient PM2.5 by ~{saving_pct:.0f}% ({base_pm:.0f} → {proj_pm:.0f} µg/m³)."

    return {
        "hour_label": best_lbl,
        "time": best_ts,
        "pm25_ug_m3": proj_pm,
        "current_pm25_ug_m3": round(base_pm, 1),
        "current_inhaled_ug": cur_dose,
        "projected_inhaled_ug": proj_dose,
        "saving_pct": saving_pct,
        "hours_from_now": best_idx,
        "anchored_to_waqi": anchored_to_waqi,
        "summary": summary,
        "hourly_pm25_window": hourly_window_out,
    }


def _build_final_recommendation(
    fastest: dict[str, Any],
    cleanest: dict[str, Any],
    routes_distinct: bool,
    best_departure: dict[str, Any] | None,
    mode: str,
) -> dict[str, Any]:
    """Synthesize route choice, departure timing, and lung-dose guidance into one final decision."""
    if routes_distinct and cleanest["inhaled_pm25_ug"] < fastest["inhaled_pm25_ug"]:
        winner = cleanest
        winner_id = "cleanest"
        winner_label = "Cleanest Alternative"
        route_save = round(fastest["inhaled_pm25_ug"] - cleanest["inhaled_pm25_ug"], 1)
        extra_min = round(cleanest["duration_min"] - fastest["duration_min"], 1)
        route_reason = f"Cuts inhaled PM2.5 by {route_save} µg vs Fastest ({extra_min:+.1f} min)."
    else:
        winner = fastest
        winner_id = "fastest"
        winner_label = "Fastest Route"
        if routes_distinct:
            detour_extra = round(cleanest["inhaled_pm25_ug"] - fastest["inhaled_pm25_ug"], 1)
            route_reason = f"Shorter exposure beats the alternative detour (saves {detour_extra} µg)."
        else:
            route_reason = "Only distinct corridor available — minimizing duration cuts total dose."

    # Timing component
    if best_departure and best_departure["hours_from_now"] > 0 and best_departure["saving_pct"] >= 3.0:
        when_label = f"Leave at {best_departure['hour_label']}"
        projected_ug = (
            float(best_departure["projected_inhaled_ug"])
            if best_departure.get("projected_inhaled_ug") is not None
            else float(winner["inhaled_pm25_ug"])
        )
        time_reason = f" Waiting +{best_departure['hours_from_now']}h trims ~{best_departure['saving_pct']:.0f}% more PM2.5."
    else:
        when_label = "Leave Now"
        projected_ug = float(winner["inhaled_pm25_ug"])
        time_reason = " Current hour is already near the cleanest 12h window."

    total_saving = round(max(0.0, float(fastest["inhaled_pm25_ug"]) - projected_ug), 2)

    # Actionable mask / transport tip strictly from projected inhaled dose & ambient PM2.5
    pm = float(winner["avg_pm25_ug_m3"])
    if mode in {"walking", "cycling"} and (projected_ug >= 120.0 or pm >= 60.0):
        tip = f"High {mode} intake (~{projected_ug:.0f} µg). Consider closed AC transit or a fitted N95 mask."
    elif mode in {"walking", "cycling"} and pm >= 35.0:
        tip = "Moderate particulate exposure — keep steady pace and wear N95 if sensitive or asthmatic."
    elif mode == "driving" and pm >= 60.0:
        tip = "Keep windows closed with cabin AC recirculation ON along arterial stretches."
    else:
        tip = "Low expected lung dose for this trip — standard travel is comfortable."

    return {
        "recommended_route_id": winner_id,
        "recommended_route_label": winner_label,
        "headline": f"Take {winner_label} · {when_label}",
        "reason": (route_reason + time_reason).strip(),
        "mask_or_mode_tip": tip,
        "projected_inhaled_ug": round(projected_ug, 2),
        "total_saving_vs_fastest_now_ug": total_saving,
    }


class RoutingService:
    """Coordinates Nominatim geocoding, dedicated foot/bike/car OSRM routing, and exposure math."""

    def __init__(
        self,
        open_meteo: OpenMeteoClient,
        waqi_client: WAQIClient | None = None,
        cpcb_client: Any | None = None,
        timeout: float = HTTP_TIMEOUT_SECONDS,
    ):
        self.open_meteo = open_meteo
        self.waqi_client = waqi_client
        self.cpcb_client = cpcb_client
        self.timeout = timeout
        self.geocode_cache = TTLCache(ttl_seconds=GEOCODE_CACHE_TTL_SECONDS)
        self.route_cache = TTLCache(ttl_seconds=ROUTE_CACHE_TTL_SECONDS)
        self._inflight: dict[str, asyncio.Lock] = {}
        self._inflight_counts: dict[str, int] = {}
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                headers={"User-Agent": NOMINATIM_USER_AGENT},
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

    async def _geocode_photon(self, client: httpx.AsyncClient, clean_q: str, limit: int) -> list[dict[str, Any]]:
        """Free keyless OSM-based backup geocoder (handles cloud IPs better than public Nominatim)."""
        resp = await client.get(
            PHOTON_GEOCODE_URL,
            params={"q": clean_q, "limit": limit, "lat": 19.076, "lon": 72.8777},
        )
        resp.raise_for_status()
        payload = resp.json()
        features = payload.get("features") or []
        results: list[dict[str, Any]] = []
        for feat in features:
            coords = (feat.get("geometry") or {}).get("coordinates") or []
            if len(coords) < 2:
                continue
            props = feat.get("properties") or {}
            parts = [props.get("name"), props.get("street"), props.get("city") or props.get("county"), props.get("state"), props.get("country")]
            dedup: list[str] = []
            for p in parts:
                s = str(p).strip() if p else ""
                if s and s.lower() not in {d.lower() for d in dedup}:
                    dedup.append(s)
            display_name = ", ".join(dedup) or clean_q
            results.append(
                {
                    "display_name": display_name,
                    "latitude": float(coords[1]),
                    "longitude": float(coords[0]),
                    "type": str(props.get("osm_value") or props.get("type") or "place"),
                }
            )
        return results

    async def _geocode_open_meteo(self, client: httpx.AsyncClient, clean_q: str, limit: int) -> list[dict[str, Any]]:
        """Secondary keyless city/place geocoder fallback."""
        resp = await client.get(
            OPEN_METEO_GEOCODE_URL,
            params={"name": clean_q, "count": limit, "language": "en", "format": "json"},
        )
        resp.raise_for_status()
        payload = resp.json()
        items = payload.get("results") or []
        results: list[dict[str, Any]] = []
        for item in items:
            if "latitude" not in item or "longitude" not in item:
                continue
            parts = [item.get("name"), item.get("admin1"), item.get("country")]
            display_name = ", ".join(str(p).strip() for p in parts if p)
            results.append(
                {
                    "display_name": display_name or clean_q,
                    "latitude": float(item["latitude"]),
                    "longitude": float(item["longitude"]),
                    "type": str(item.get("feature_code") or "place"),
                }
            )
        return results

    async def geocode_place(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        clean_q = query.strip()
        cache_key = f"geo:{clean_q.lower()}:{limit}"
        cached = self.geocode_cache.get(cache_key)
        if cached is not None:
            return cached

        async with self._key_lock(cache_key):
            cached = self.geocode_cache.get(cache_key)
            if cached is not None:
                return cached

            client = self._get_client()
            results: list[dict[str, Any]] | None = None
            last_exc: Exception | None = None

            # 1) Primary: Nominatim (biased toward India)
            try:
                resp = await client.get(
                    f"{NOMINATIM_BASE_URL}/search",
                    params={
                        "q": clean_q,
                        "format": "jsonv2",
                        "limit": limit,
                        "viewbox": "68.0,35.5,97.5,6.5",
                        "bounded": 0,
                    },
                )
                resp.raise_for_status()
                items = resp.json()
                results = [
                    {
                        "display_name": str(item.get("display_name", "")),
                        "latitude": float(item["lat"]),
                        "longitude": float(item["lon"]),
                        "type": str(item.get("type", "place")),
                    }
                    for item in items
                    if "lat" in item and "lon" in item
                ]
            except Exception as exc:
                last_exc = exc
                logger.warning("Nominatim geocode failed (%s); trying Photon backup.", type(exc).__name__)

            # 2) Backup: Photon (Komoot, OSM-powered)
            if results is None:
                try:
                    results = await self._geocode_photon(client, clean_q, limit)
                except Exception as exc:
                    last_exc = exc
                    logger.warning("Photon geocode failed (%s); trying Open-Meteo Geocoding.", type(exc).__name__)

            # 3) Secondary backup: Open-Meteo Geocoding
            if results is None:
                try:
                    results = await self._geocode_open_meteo(client, clean_q, limit)
                except Exception as exc:
                    last_exc = exc
                    logger.warning("Open-Meteo geocode failed (%s).", type(exc).__name__)

            if results is None:
                stale = self.geocode_cache.get(cache_key, allow_stale=True)
                if stale is not None:
                    return stale
                raise UpstreamAPIError(
                    f"Location search temporarily unavailable ({type(last_exc).__name__})."
                ) from last_exc

            self.geocode_cache.set(cache_key, results)
            return results

    def _profile_endpoint(self, mode: str) -> tuple[str, str, str]:
        if mode == "walking":
            return OSRM_FOOT_BASE_URL, "foot", "fossgis_foot"
        if mode == "cycling":
            return OSRM_BIKE_BASE_URL, "bike", "fossgis_bike"
        return OSRM_BASE_URL, "driving", "osrm_driving"

    async def _fetch_osrm_routes(
        self,
        waypoints: list[tuple[float, float]],
        alternatives: bool = True,
        mode: str = "driving",
    ) -> list[dict[str, Any]]:
        base_url, profile, _ = self._profile_endpoint(mode)
        coord_str = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in waypoints)
        url = f"{base_url}/route/v1/{profile}/{coord_str}"
        params = {
            "alternatives": "true" if alternatives else "false",
            "geometries": "geojson",
            "overview": "full",
            "steps": "true",
        }
        try:
            client = self._get_client()
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise UpstreamAPIError(f"OSRM routing failed ({profile}): {exc}") from exc

        if data.get("code") != "Ok" or not data.get("routes"):
            raise UpstreamAPIError(f"OSRM returned no route ({profile}): {data.get('code', 'unknown')}")
        return list(data["routes"])

    async def _fetch_routes_with_fallback(
        self,
        waypoints: list[tuple[float, float]],
        alternatives: bool,
        mode: str,
    ) -> tuple[list[dict[str, Any]], str]:
        _, _, profile_tag = self._profile_endpoint(mode)
        try:
            routes = await self._fetch_osrm_routes(waypoints, alternatives=alternatives, mode=mode)
            return routes, profile_tag
        except TypeError:
            # Backward compatibility with unit-test stubs that accept `(waypoints, alternatives=...)`.
            routes = await self._fetch_osrm_routes(waypoints, alternatives=alternatives)
            return routes, "osrm_driving_scaled" if mode != "driving" else "osrm_driving"
        except UpstreamAPIError:
            if mode == "driving":
                raise
            logger.info("Dedicated %s profile unavailable; falling back to scaled OSRM driving.", mode)
            routes = await self._fetch_osrm_routes(waypoints, alternatives=alternatives, mode="driving")
            return routes, "osrm_driving_scaled"

    async def _safe_midpoint_hourly(self, lat: float, lon: float) -> dict[str, Any] | None:
        fn = getattr(self.open_meteo, "get_live_and_recent_aq", None)
        if fn is None:
            return None
        try:
            return await fn(lat, lon)
        except Exception:
            return None

    async def compute_cleanpath(
        self,
        start_lat: float,
        start_lon: float,
        end_lat: float,
        end_lon: float,
        mode: str = "walking",
    ) -> dict[str, Any]:
        norm_mode = mode.strip().lower()
        if norm_mode not in MODE_VENTILATION_RATES_M3_HR:
            norm_mode = "walking"

        # 3-decimal (~110 m) cache key so near-identical clicks reuse cached routes cleanly.
        cache_key = f"cp:{start_lat:.3f},{start_lon:.3f}:{end_lat:.3f},{end_lon:.3f}:{norm_mode}"
        cached = self.route_cache.get(cache_key)
        if cached is not None:
            return cached

        async with self._key_lock(cache_key):
            cached = self.route_cache.get(cache_key)
            if cached is not None:
                return cached

            mid_lat = (start_lat + end_lat) / 2.0
            mid_lon = (start_lon + end_lon) / 2.0

            # Kick off primary routes + midpoint hourly forecast + WAQI + cached CPCB stations concurrently!
            route_task = self._fetch_routes_with_fallback(
                [(start_lat, start_lon), (end_lat, end_lon)],
                alternatives=True,
                mode=norm_mode,
            )
            hourly_task = self._safe_midpoint_hourly(mid_lat, mid_lon)

            pad = 0.14
            b_lat_min = min(start_lat, end_lat) - pad
            b_lon_min = min(start_lon, end_lon) - pad
            b_lat_max = max(start_lat, end_lat) + pad
            b_lon_max = max(start_lon, end_lon) + pad

            if self.waqi_client is not None and self.waqi_client.configured:
                waqi_task = self.waqi_client.get_stations_in_bounds(
                    b_lat_min, b_lon_min, b_lat_max, b_lon_max, allow_uid_fallback=False
                )
            else:
                waqi_task = asyncio.sleep(0, result=[])

            in_india_bbox = 6.0 <= mid_lat <= 37.5 and 67.5 <= mid_lon <= 98.0
            if in_india_bbox and self.cpcb_client is not None and self.cpcb_client.configured:
                cpcb_task = self.cpcb_client.get_stations_in_bounds(
                    b_lat_min, b_lon_min, b_lat_max, b_lon_max, wait_timeout=1.5
                )
            else:
                cpcb_task = asyncio.sleep(0, result=[])

            (candidates, routing_profile), mid_aq, waqi_stations, cpcb_raw = await asyncio.gather(
                route_task, hourly_task, waqi_task, cpcb_task
            )

            direct_route = min(candidates, key=lambda r: float(r["duration"]))
            unique_routes: list[dict[str, Any]] = [direct_route]
            for r in candidates:
                if all(routes_are_distinct(r, ex) for ex in unique_routes):
                    unique_routes.append(r)

            # B7: Query BOTH perpendicular offset sides concurrently when only 1 route came back.
            if len(unique_routes) < 2:
                trip_km = haversine_km(start_lat, start_lon, end_lat, end_lon)
                offset_km = max(0.35, min(1.2, trip_km * 0.14))
                offset_mode = "driving" if routing_profile == "osrm_driving_scaled" else norm_mode
                wps = [
                    compute_offset_waypoint(start_lat, start_lon, end_lat, end_lon, offset_km=offset_km, side=side)
                    for side in (1, -1)
                ]
                alt_results = await asyncio.gather(
                    *(
                        self._fetch_routes_with_fallback(
                            [(start_lat, start_lon), wp, (end_lat, end_lon)],
                            alternatives=False,
                            mode=offset_mode,
                        )
                        for wp in wps
                    ),
                    return_exceptions=True,
                )
                for res in alt_results:
                    if isinstance(res, Exception):
                        continue
                    alt_routes, _ = res
                    if not alt_routes:
                        continue
                    cand = alt_routes[0]
                    if all(routes_are_distinct(cand, ex) for ex in unique_routes):
                        unique_routes.append(cand)
                        break

            # A5: Merge cached official CPCB stations (exact PM2.5 + NO2, 0 extra HTTP!) with WAQI stations.
            cpcb_rows: list[dict[str, Any]] = []
            if isinstance(cpcb_raw, list) and cpcb_raw and self.cpcb_client is not None:
                conv_fn = getattr(self.cpcb_client, "to_station_rows", None)
                if conv_fn is not None:
                    cpcb_rows = [r for r in conv_fn(cpcb_raw) if r.get("est_pm25_ug_m3") is not None]

            merged_stations: list[dict[str, Any]] = []
            seen_cells: set[tuple[int, int]] = set()
            for st in cpcb_rows:
                cell = (round(float(st["latitude"]) * 100), round(float(st["longitude"]) * 100))
                if cell in seen_cells:
                    continue
                seen_cells.add(cell)
                merged_stations.append(st)

            waqi_only: list[dict[str, Any]] = []
            if isinstance(waqi_stations, list):
                for st in waqi_stations:
                    cell = (round(float(st["latitude"]) * 100), round(float(st["longitude"]) * 100))
                    if cell in seen_cells:
                        continue
                    seen_cells.add(cell)
                    waqi_only.append(st)

            cpcb_used = len(merged_stations)
            waqi_exact_count = 0
            if waqi_only and (cpcb_used + len(waqi_only)) >= 2 and self.waqi_client is not None:
                waqi_only = sorted(
                    waqi_only,
                    key=lambda s: haversine_km(mid_lat, mid_lon, float(s["latitude"]), float(s["longitude"])),
                )
                enrich_fn = getattr(self.waqi_client, "enrich_stations_exact_pm25", None)
                if enrich_fn is not None:
                    waqi_only, waqi_exact_count = await enrich_fn(waqi_only, max_stations=6)

            waqi_used = len(waqi_only)
            idw_stations = merged_stations + waqi_only
            use_waqi_idw = len(idw_stations) >= 2
            exact_pm25_count = cpcb_used + waqi_exact_count

            if not use_waqi_idw:
                pm25_source = "open_meteo_cams"
            elif cpcb_used > 0 and waqi_used > 0:
                pm25_source = "cpcb_waqi_idw"
            elif cpcb_used > 0:
                pm25_source = "cpcb_idw"
            else:
                pm25_source = "waqi_idw"

            # A4: True arc-length sampling across all candidate routes; single-batch call for CAMS fallback.
            selected_routes = unique_routes[:3]
            sampled_list = [sample_polyline(r["geometry"]["coordinates"], max_points=8) for r in selected_routes]
            no2_by_route: list[list[float | None]]
            if use_waqi_idw:
                pm_by_route = [
                    [idw_interpolate_pm25(lat, lon, idw_stations) for lat, lon in sampled]
                    for sampled in sampled_list
                ]
                no2_by_route = [
                    [idw_interpolate_field(lat, lon, idw_stations, field="est_no2_ug_m3") for lat, lon in sampled]
                    for sampled in sampled_list
                ]
            else:
                flat_points = [pt for sampled in sampled_list for pt in sampled]
                flat_pm = await self.open_meteo.get_batch_pm25(flat_points)
                pm_by_route = []
                cursor = 0
                for sampled in sampled_list:
                    pm_by_route.append(flat_pm[cursor : cursor + len(sampled)])
                    cursor += len(sampled)
                no2_by_route = [[None] * len(sampled) for sampled in sampled_list]

            # Evaluate metrics per route
            evaluated: list[dict[str, Any]] = []
            for idx, (route, sampled, pm_vals, no2_vals) in enumerate(
                zip(selected_routes, sampled_list, pm_by_route, no2_by_route)
            ):
                coords = route["geometry"]["coordinates"]
                valid_pm = [v for v in pm_vals if v is not None]
                avg_pm25 = float(sum(valid_pm) / len(valid_pm)) if valid_pm else 0.0
                valid_no2 = [v for v in no2_vals if v is not None]
                avg_no2 = round(float(sum(valid_no2) / len(valid_no2)), 1) if valid_no2 else None

                dist_km = float(route["distance"]) / 1000.0
                if routing_profile == "osrm_driving_scaled" and norm_mode == "walking":
                    duration_min = (dist_km / 4.8) * 60.0
                elif routing_profile == "osrm_driving_scaled" and norm_mode == "cycling":
                    duration_min = (dist_km / 15.0) * 60.0
                else:
                    duration_min = float(route["duration"]) / 60.0

                corridor_factor, highway_pct = compute_corridor_exposure_factor(route)
                inhaled_ug = compute_exposure_ug(avg_pm25 * corridor_factor, duration_min, norm_mode)
                samples_out = [
                    {
                        "latitude": round(lat, 5),
                        "longitude": round(lon, 5),
                        "pm25_ug_m3": round(float(pm), 2) if pm is not None else None,
                    }
                    for (lat, lon), pm in zip(sampled, pm_vals)
                ]
                evaluated.append(
                    {
                        "id": f"route_{idx}",
                        "label": "Fastest Route" if route is direct_route else f"Alternative Route {idx}",
                        "geometry": {"type": "LineString", "coordinates": coords},
                        "distance_km": round(dist_km, 2),
                        "duration_min": round(duration_min, 1),
                        "avg_pm25_ug_m3": round(avg_pm25, 2),
                        "avg_no2_ug_m3": avg_no2,
                        "corridor_factor": corridor_factor,
                        "highway_pct": highway_pct,
                        "inhaled_pm25_ug": inhaled_ug,
                        "samples": samples_out,
                    }
                )

            fastest = min(evaluated, key=lambda r: r["duration_min"])
            fastest["label"] = "Fastest Route"

            # A2: Rank alternative strictly by total INHALED DOSE first (not avg concentration alone!).
            others = [r for r in evaluated if r["id"] != fastest["id"]]
            if others:
                cleanest = min(
                    others,
                    key=lambda r: (r["inhaled_pm25_ug"], r["avg_pm25_ug_m3"], r["duration_min"]),
                )
                cleanest["label"] = "Cleanest Alternative"
                distinct_found = True
            else:
                cleanest = fastest
                distinct_found = False

            exposure_saved_ug = round(fastest["inhaled_pm25_ug"] - cleanest["inhaled_pm25_ug"], 2)
            exposure_saved_pct = (
                round((exposure_saved_ug / fastest["inhaled_pm25_ug"]) * 100.0, 1)
                if fastest["inhaled_pm25_ug"] > 0
                else 0.0
            )
            best_route_for_timing = (
                cleanest if (distinct_found and cleanest["inhaled_pm25_ug"] < fastest["inhaled_pm25_ug"]) else fastest
            )
            best_departure = _build_best_departure(
                mid_aq,
                route_pm25=best_route_for_timing["avg_pm25_ug_m3"],
                route_inhaled_ug=best_route_for_timing["inhaled_pm25_ug"],
                anchored_to_waqi=use_waqi_idw,
            )
            final_rec = _build_final_recommendation(
                fastest=fastest,
                cleanest=cleanest,
                routes_distinct=distinct_found,
                best_departure=best_departure,
                mode=norm_mode,
            )

            profile_note = {
                "fossgis_foot": "dedicated pedestrian routing",
                "fossgis_bike": "dedicated cycling routing",
                "osrm_driving": "driving routing",
                "osrm_driving_scaled": "scaled driving fallback",
            }.get(routing_profile, routing_profile)

            if use_waqi_idw:
                src_label = (
                    f"{cpcb_used} official CPCB + {waqi_used} WAQI stations"
                    if cpcb_used > 0 and waqi_used > 0
                    else (f"{cpcb_used} official CPCB stations" if cpcb_used > 0 else f"{waqi_used} live WAQI stations")
                )
                exact_note = (
                    f"{exact_pm25_count} with exact PM2.5"
                    if exact_pm25_count > 0
                    else "estimated via EPA PM2.5 inverse"
                )
                data_note = (
                    f"Arc-length IDW across {src_label} ({exact_note}), "
                    f"using {profile_note} and corridor road-class weighting."
                )
            elif abs(fastest["avg_pm25_ug_m3"] - cleanest["avg_pm25_ug_m3"]) < 0.1:
                data_note = (
                    f"Both routes lie inside the same ~40 km Open-Meteo CAMS cell; exposure reflects "
                    f"{profile_note}, corridor road-class weighting, duration, and breathing rate."
                )
            else:
                data_note = (
                    f"Arc-length PM2.5 sampled in one batch via Open-Meteo CAMS (~40 km grid) with "
                    f"{profile_note} and corridor road-class weighting."
                )

            result = {
                "mode": norm_mode,
                "ventilation_rate_m3_hr": MODE_VENTILATION_RATES_M3_HR[norm_mode],
                "fastest_route": fastest,
                "cleanest_route": cleanest,
                "tradeoff": {
                    "routes_distinct": distinct_found,
                    "exposure_saved_ug": exposure_saved_ug,
                    "exposure_saved_pct": exposure_saved_pct,
                    "extra_duration_min": round(cleanest["duration_min"] - fastest["duration_min"], 1),
                    "extra_distance_km": round(cleanest["distance_km"] - fastest["distance_km"], 2),
                    "pm25_source": pm25_source,
                    "routing_profile": routing_profile,
                    "stations_used": len(idw_stations) if use_waqi_idw else 0,
                    "exact_pm25_stations": exact_pm25_count,
                    "best_departure": best_departure,
                    "final_recommendation": final_rec,
                    "data_note": data_note,
                },
            }
            self.route_cache.set(cache_key, result)
            return result
