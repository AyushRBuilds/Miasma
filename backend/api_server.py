"""FastAPI server for Miasma — Air Quality Forecaster & CleanPath Router.

Run with (matching the Miasma README):
    python -m uvicorn backend.api_server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import csv
import logging
import os
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from backend.config import (
    BENCHMARKS_PLOTS_DIR,
    CORS_ORIGINS,
    HORIZONS,
    INDIA_CITIES,
    MODE_VENTILATION_RATES_M3_HR,
    MUMBAI_ZONES,
    POLLUTANTS,
    is_in_india_bbox,
)
from backend.schemas import (
    CleanPathResponse,
    CurrentAirResponse,
    ForecastResponse,
    GeocodeResponse,
    HealthResponse,
    HourlyResponse,
    LeaderboardResponse,
)
from backend.services.advisories import build_advisories
from backend.services.aqi import assess_aqi, get_category
from backend.services.cpcb_datagov import CPCBDataGovClient
from backend.services.forecasting import ForecasterService
from backend.services.open_meteo import OpenMeteoClient, UpstreamAPIError
from backend.services.openaq import OpenAQClient
from backend.services.routing import RoutingService, haversine_km
from backend.services.waqi import WAQIClient

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
# Prevent httpx INFO logs from ever printing query strings containing API keys/tokens.
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("miasma.api")

open_meteo_client = OpenMeteoClient()
cpcb_client = CPCBDataGovClient()
openaq_client = OpenAQClient()
waqi_client = WAQIClient()
forecaster = ForecasterService()
routing_service = RoutingService(open_meteo_client, waqi_client=waqi_client, cpcb_client=cpcb_client)


_WORLI_BENCHMARK_CACHE: list[dict[str, Any]] | None = None


async def _warm_cpcb_cache() -> None:
    try:
        count = await cpcb_client.warm_cache()
        logger.info("Pre-warmed CPCB data.gov.in cache (%d active stations nationwide).", count)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("CPCB cache warm-up skipped (%s).", type(exc).__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _WORLI_BENCHMARK_CACHE
    loaded = forecaster.load()
    _WORLI_BENCHMARK_CACHE = _load_worli_benchmark_rows()
    warm_task: asyncio.Task[None] | None = None
    if cpcb_client.configured and not os.getenv("PYTEST_CURRENT_TEST"):
        warm_task = asyncio.create_task(_warm_cpcb_cache())
    logger.info("Miasma API startup complete (%d XGBoost delta models loaded).", loaded)
    try:
        yield
    finally:
        if warm_task is not None and not warm_task.done():
            warm_task.cancel()
            try:
                await warm_task
            except (asyncio.CancelledError, Exception):
                pass
        await asyncio.gather(
            open_meteo_client.aclose(),
            cpcb_client.aclose(),
            openaq_client.aclose(),
            waqi_client.aclose(),
            routing_service.aclose(),
            return_exceptions=True,
        )


app = FastAPI(
    title="Miasma Air Quality & CleanPath API",
    description=(
        "Pan-India 7-day multi-pollutant XGBoost (delta) forecasting (PM2.5, PM10, NO2, SO2, O3), "
        "4-tier Day-0 telemetry (CPCB data.gov.in → OpenAQ v3 → WAQI → Open-Meteo CAMS), "
        "dual CPCB/EPA health guardrails (with CO/NH3), and FOSSGIS/OSRM CleanPath routing."
    ),
    version="2.2.0",
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_worli_benchmark_rows() -> list[dict[str, Any]]:
    csv_path = BENCHMARKS_PLOTS_DIR / "fair_2x2_showdown.csv"
    if not csv_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    "model": row.get("model", ""),
                    "val_2024_rmse": _maybe_float(row.get("val_2024_rmse")),
                    "test_all_rmse": _maybe_float(row.get("test_all_rmse")),
                    "test_all_mae": _maybe_float(row.get("test_all_mae")),
                    "test_all_r2": _maybe_float(row.get("test_all_r2")),
                    "test_meas_rmse": _maybe_float(row.get("test_meas_rmse")),
                    "test_meas_r2": _maybe_float(row.get("test_meas_r2")),
                    "note": row.get("note", ""),
                }
            )
    return rows


def _maybe_float(val: str | None) -> float | None:
    if val is None or val.strip() == "" or val.strip().lower() == "nan":
        return None
    try:
        return round(float(val), 4)
    except ValueError:
        return None


@app.get("/", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="miasma-api",
        version="2.2.0",
        loaded_models=forecaster.model_count,
        global_loaded_models=forecaster.global_model_count,
        expected_models=len(POLLUTANTS) * len(HORIZONS),
        model_architecture=str(forecaster.meta.get("architecture", "XGBoost-Direct-Delta")),
    )


@app.get("/stations")
def list_stations() -> dict[str, Any]:
    global _WORLI_BENCHMARK_CACHE
    if _WORLI_BENCHMARK_CACHE is None:
        _WORLI_BENCHMARK_CACHE = _load_worli_benchmark_rows()
    return {
        "cities": INDIA_CITIES,
        "zones": MUMBAI_ZONES,
        "model_meta": {
            "architecture": forecaster.meta.get("architecture"),
            "trained_at_utc": forecaster.meta.get("trained_at_utc"),
            "data_source": forecaster.meta.get("data_source"),
            "date_range": forecaster.meta.get("date_range"),
            "wins_vs_naive": forecaster.meta.get("wins_vs_naive"),
            "pollutants": forecaster.meta.get("pollutants", list(POLLUTANTS)),
            "horizons": forecaster.meta.get("horizons", list(HORIZONS)),
            "models": forecaster.meta.get("models", {}),
        },
        "global_model_meta": (
            {
                "architecture": forecaster.global_meta.get("architecture"),
                "zone_count": forecaster.global_meta.get("zone_count"),
                "wins_vs_naive": forecaster.global_meta.get("wins_vs_naive"),
                "eval_subset_wins_vs_prev": forecaster.global_meta.get("eval_subset_wins_vs_prev"),
                "date_range": forecaster.global_meta.get("date_range"),
                "models": forecaster.global_meta.get("models", {}),
            }
            if forecaster.global_meta
            else None
        ),
        "worli_paper_benchmark": _WORLI_BENCHMARK_CACHE,
    }


@app.get("/geocode", response_model=GeocodeResponse)
async def geocode(q: str = Query(..., min_length=2, max_length=120, description="Place name to geocode")):
    try:
        results = await routing_service.geocode_place(q)
    except UpstreamAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return GeocodeResponse(query=q, results=results)


def _merge_station_readings(primary: dict[str, Any], fallbacks: list[dict[str, Any] | None]) -> dict[str, Any]:
    """Backfill any missing pollutants/weather on the primary station from nearby OpenAQ/WAQI stations."""
    merged = {
        **primary,
        "pollutants_ug_m3": dict(primary.get("pollutants_ug_m3") or {}),
        "extra_pollutants": dict(primary.get("extra_pollutants") or {}),
        "weather": dict(primary.get("weather") or {}),
    }
    for fb in fallbacks:
        if not fb:
            continue
        fb_poll = fb.get("pollutants_ug_m3") or {}
        for p in POLLUTANTS:
            if merged["pollutants_ug_m3"].get(p) is None and fb_poll.get(p) is not None:
                merged["pollutants_ug_m3"][p] = float(fb_poll[p])
        fb_extra = fb.get("extra_pollutants") or {}
        for ek, ev in fb_extra.items():
            if merged["extra_pollutants"].get(ek) is None and ev is not None:
                merged["extra_pollutants"][ek] = ev
        fb_wx = fb.get("weather") or {}
        for wk, wv in fb_wx.items():
            if merged["weather"].get(wk) is None and wv is not None:
                merged["weather"][wk] = wv
        if merged.get("reported_us_aqi") is None and fb.get("reported_us_aqi") is not None:
            merged["reported_us_aqi"] = fb["reported_us_aqi"]
    return merged


async def _resolve_day0_station(lat: float, lon: float) -> dict[str, Any] | None:
    """Resolve best Day-0 ground station: CPCB official (India bbox) -> OpenAQ v3 -> WAQI.

    If the primary station is missing any core pollutants (e.g. a partial CPCB sensor publishing
    only O3/CO), backfill those gaps from OpenAQ v3 and WAQI before falling back to Open-Meteo.
    """
    cpcb_st: dict[str, Any] | None = None
    if cpcb_client.configured and is_in_india_bbox(lat, lon):
        try:
            cpcb_st = await asyncio.wait_for(cpcb_client.get_nearest_station(lat, lon), timeout=3.0)
        except asyncio.TimeoutError:
            logger.info("CPCB data.gov.in still warming/slow (>3s); falling through to OpenAQ/WAQI.")

    # Fast path: CPCB already has all 5 core pollutants.
    if cpcb_st is not None:
        cpcb_poll = cpcb_st.get("pollutants_ug_m3") or {}
        if all(cpcb_poll.get(p) is not None for p in POLLUTANTS):
            return cpcb_st

    oaq_res, waqi_res = await asyncio.gather(
        openaq_client.get_nearest_station(lat, lon),
        waqi_client.get_nearest_station(lat, lon),
        return_exceptions=True,
    )
    oaq_st = None if isinstance(oaq_res, BaseException) else oaq_res
    waqi_st = None if isinstance(waqi_res, BaseException) else waqi_res

    if cpcb_st is not None:
        return _merge_station_readings(cpcb_st, [oaq_st, waqi_st])
    if oaq_st is not None:
        return _merge_station_readings(oaq_st, [waqi_st])
    return waqi_st


def _fuse_day0_station(
    aq: dict[str, Any],
    wx: dict[str, Any],
    station: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str, str]:
    """Fuse nearest physical ground station (CPCB / OpenAQ / WAQI) with Open-Meteo backfill."""
    if station is None:
        return None, None, "live_open_meteo", aq["observed_at"]

    st_source = str(station.get("source") or "live_waqi_station")
    st_pollutants = station["pollutants_ug_m3"]
    extra_pollutants = dict(station.get("extra_pollutants") or {})
    official_sub_indices = dict(station.get("official_cpcb_sub_indices") or {}) or None
    om_pollutants = aq["current"]
    fused: dict[str, float | None] = {}
    station_measured: list[str] = []
    backfilled: list[str] = []

    for p in POLLUTANTS:
        if st_pollutants.get(p) is not None:
            fused[p] = float(st_pollutants[p])
            station_measured.append(p)
        else:
            fused[p] = om_pollutants.get(p)
            backfilled.append(p)

    # Blend weather snapshot: prefer station readings where present, fallback to Open-Meteo.
    st_wx = station.get("weather") or {}
    fused_wx = {
        k: st_wx[k] if st_wx.get(k) is not None else wx["current"].get(k)
        for k in ("at", "rh", "ws", "wd", "bp")
    }
    station_info = {
        "name": station["station_name"],
        "url": station["station_url"],
        "distance_km": station["distance_km"],
        "reported_us_aqi": station.get("reported_us_aqi"),
        "backfilled_pollutants": backfilled,
    }
    override = {
        "source": st_source,
        "pollutants": fused,
        "extra_pollutants": extra_pollutants,
        "official_cpcb_sub_indices": official_sub_indices,
        "weather": fused_wx,
        "station_measured": station_measured,
        "backfilled_pollutants": backfilled,
    }
    observed_at = station.get("observed_at") or aq["observed_at"]
    return override, station_info, st_source, observed_at


_IST_TZ = timezone(timedelta(hours=5, minutes=30))


def _parse_iso_origin_date(raw_ts: str, fallback: date) -> str:
    """Parse ISO (YYYY-MM-DD) or CPCB (DD-MM-YYYY) timestamps into a guaranteed YYYY-MM-DD string."""
    s = raw_ts.strip()
    if s.upper().endswith("IST"):
        s = s[:-3].strip()
    if len(s) >= 10:
        head = s[:10]
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
            try:
                return datetime.strptime(head, fmt).date().isoformat()
            except ValueError:
                continue
    return fallback.isoformat()


def _build_station_fallback_aq(station: dict[str, Any]) -> dict[str, Any]:
    """Build a minimal honest AQ context from a live ground station when Open-Meteo AQ is 429/down."""
    now_ist = datetime.now(_IST_TZ)
    observed_at = str(station.get("observed_at") or now_ist.isoformat(timespec="minutes"))
    origin_date = _parse_iso_origin_date(observed_at, now_ist.date())
    st_poll = station.get("pollutants_ug_m3") or {}
    current = {p: (float(st_poll[p]) if st_poll.get(p) is not None else None) for p in POLLUTANTS}
    recent_by_lag = {
        p: [float(current[p])] * 7 if current[p] is not None else [0.0] * 7
        for p in POLLUTANTS
    }
    return {
        "observed_at": observed_at,
        "origin_date": origin_date,
        "current": current,
        "o3_max8h_today": current.get("o3"),
        "daily_by_date": {origin_date: dict(current)},
        "recent_by_lag": recent_by_lag,
        "hourly_24h": [],
        "is_station_fallback": True,
    }


def _build_station_fallback_wx(station: dict[str, Any] | None) -> dict[str, Any]:
    """Build a minimal weather context from station telemetry if Open-Meteo & MET Norway both fail."""
    st_wx = (station or {}).get("weather") or {}
    current: dict[str, float | None] = {}
    for k in ("at", "rh", "ws", "wd", "bp"):
        val = st_wx.get(k)
        try:
            current[k] = float(val) if val is not None else None
        except (TypeError, ValueError):
            current[k] = None
    return {"current": current, "daily_by_date": {}}


async def _resolve_resilient_context(lat: float, lon: float) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Fetch Open-Meteo AQ, weather (with MET Norway backup), and ground station independently.

    Ensures a live CPCB / OpenAQ / WAQI station still powers Day 0 and XGBoost Days 1-7
    even when Open-Meteo rate-limits Render Free's shared outbound IP.
    """
    aq_res, wx_res, st_res = await asyncio.gather(
        open_meteo_client.get_live_and_recent_aq(lat, lon),
        open_meteo_client.get_weather_context(lat, lon),
        _resolve_day0_station(lat, lon),
        return_exceptions=True,
    )
    station: dict[str, Any] | None = None if isinstance(st_res, BaseException) else st_res
    if isinstance(st_res, BaseException):
        logger.warning("Day-0 ground station lookup failed (%s).", type(st_res).__name__)

    if isinstance(aq_res, BaseException):
        if station is None:
            if isinstance(aq_res, UpstreamAPIError):
                raise aq_res
            raise UpstreamAPIError(f"Air-quality providers unavailable ({type(aq_res).__name__}).") from aq_res
        logger.warning(
            "Open-Meteo AQ unavailable (%s); anchoring live forecast directly on ground station '%s'.",
            type(aq_res).__name__,
            station.get("source"),
        )
        aq = _build_station_fallback_aq(station)
    else:
        aq = aq_res

    if isinstance(wx_res, BaseException):
        logger.warning("Weather providers unavailable (%s); using station/default weather.", type(wx_res).__name__)
        wx = _build_station_fallback_wx(station)
    else:
        wx = wx_res

    return aq, wx, station


@app.get("/current", response_model=CurrentAirResponse)
async def get_current(
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
):
    try:
        aq, wx, station = await _resolve_resilient_context(latitude, longitude)
    except UpstreamAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    override, station_info, source, observed_at = _fuse_day0_station(aq, wx, station)

    official_sub_indices: dict[str, int] | None = None
    raw_out: dict[str, float | None]
    if override is not None:
        pollutants = override["pollutants"]
        extra_poll = override.get("extra_pollutants") or {}
        official_sub_indices = override.get("official_cpcb_sub_indices")
        weather = override["weather"]
        aqi_inputs = dict(pollutants)
        aqi_inputs.update(extra_poll)
        raw_out = dict(pollutants)
        for extra_k in ("co", "nh3"):
            if extra_poll.get(extra_k) is not None:
                raw_out[extra_k] = round(float(extra_poll[extra_k]), 3 if extra_k == "co" else 2)
        if "o3" in override["backfilled_pollutants"] and aq.get("o3_max8h_today") is not None:
            aqi_inputs["o3"] = float(aq["o3_max8h_today"])
    else:
        pollutants = aq["current"]
        raw_out = dict(pollutants)
        weather = wx["current"]
        # Official CPCB & US EPA O3 breakpoints require an 8-hour rolling average, not a 1-hour afternoon spike.
        aqi_inputs = dict(pollutants)
        if aq.get("o3_max8h_today") is not None:
            aqi_inputs["o3"] = float(aq["o3_max8h_today"])

    aqi_info = assess_aqi(aqi_inputs, scale="in", official_sub_indices=official_sub_indices)
    us_aqi_info = assess_aqi(aqi_inputs, scale="us")
    advisories = build_advisories(str(aqi_info["category"]), aqi_info["dominant_pollutant"], scale="in")  # type: ignore[arg-type]
    us_advisories = build_advisories(str(us_aqi_info["category"]), us_aqi_info["dominant_pollutant"], scale="us")  # type: ignore[arg-type]

    return CurrentAirResponse(
        latitude=latitude,
        longitude=longitude,
        observed_at=observed_at,
        source=source,
        station_info=station_info,
        raw_pollutants_ug_m3=raw_out,
        aqi_assessment=aqi_info,
        us_aqi_assessment=us_aqi_info,
        weather=weather,
        advisories=advisories,
        us_advisories=us_advisories,
    )


@app.get("/forecast", response_model=ForecastResponse)
async def get_forecast(
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
):
    if forecaster.model_count == 0:
        raise HTTPException(
            status_code=503,
            detail="XGBoost models are not loaded yet. Run `python -m backend.training.train_xgboost`.",
        )
    try:
        aq, wx, station = await _resolve_resilient_context(latitude, longitude)
    except UpstreamAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    override, station_info, source, observed_at = _fuse_day0_station(aq, wx, station)

    days = forecaster.build_7day_forecast(latitude, longitude, aq, wx, day0_override=override)
    use_global, _, active_meta = forecaster.select_ensemble(latitude, longitude)
    zone_count = int(active_meta.get("zone_count") or len(active_meta.get("zones") or []))
    arch_base = str(active_meta.get("architecture", "XGBoost-Direct-Delta"))
    arch_label = (
        f"{arch_base} (Global {zone_count}-zone)"
        if use_global
        else f"{arch_base} (India {zone_count or 12}-city)"
    )
    return ForecastResponse(
        latitude=latitude,
        longitude=longitude,
        observed_at=observed_at,
        source=source,
        station_info=station_info,
        model_architecture=arch_label,
        forecast=days,
    )


@app.get("/hourly", response_model=HourlyResponse)
async def get_hourly(
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
):
    try:
        aq = await open_meteo_client.get_live_and_recent_aq(latitude, longitude)
    except UpstreamAPIError as exc:
        logger.warning("Hourly 24h series unavailable (%s); returning empty hourly array.", exc)
        return HourlyResponse(
            latitude=latitude,
            longitude=longitude,
            observed_at=datetime.now(_IST_TZ).isoformat(timespec="minutes"),
            source="hourly_unavailable",
            hours=[],
        )

    hours_out: list[dict[str, Any]] = []
    for item in aq.get("hourly_24h", []):
        ts = str(item["time"])
        hh = int(ts[11:13]) if len(ts) >= 13 else 0
        suffix = "AM" if hh < 12 else "PM"
        hr12 = hh % 12 or 12
        poll = item["raw_pollutants_ug_m3"]
        hours_out.append(
            {
                "time": ts,
                "hour_label": f"{hr12} {suffix}",
                "raw_pollutants_ug_m3": poll,
                "aqi_assessment": assess_aqi(poll, scale="in"),
                "us_aqi_assessment": assess_aqi(poll, scale="us"),
            }
        )

    return HourlyResponse(
        latitude=latitude,
        longitude=longitude,
        observed_at=aq["observed_at"],
        source="open_meteo_hourly",
        hours=hours_out,
    )


def _merge_station_lists(
    cpcb_rows: list[dict[str, Any]],
    waqi_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge official CPCB rows with WAQI rows, deduplicating ~1.1 km cells (CPCB wins ties)."""
    merged: list[dict[str, Any]] = []
    seen_cells: set[tuple[int, int]] = set()
    seen_names: set[str] = set()
    for s in cpcb_rows:
        name_k = s["name"].strip().lower()
        cell = (round(float(s["latitude"]) * 100), round(float(s["longitude"]) * 100))
        if name_k in seen_names or cell in seen_cells:
            continue
        seen_names.add(name_k)
        seen_cells.add(cell)
        merged.append({**s, "source": "cpcb_official"})
    for s in waqi_rows:
        name_k = s["name"].strip().lower()
        cell = (round(float(s["latitude"]) * 100), round(float(s["longitude"]) * 100))
        if name_k in seen_names or cell in seen_cells:
            continue
        seen_names.add(name_k)
        seen_cells.add(cell)
        merged.append({**s, "source": s.get("source") or "waqi"})
    return merged


@app.get("/leaderboard", response_model=LeaderboardResponse)
async def get_leaderboard(
    scope: str = Query("india", pattern="^(india|world|nearby|mumbai)$"),
    sort: str = Query("worst", pattern="^(worst|cleanest)$"),
    sort_by: str = Query("us", pattern="^(us|in)$"),
    q: str | None = Query(None, max_length=80),
    limit: int = Query(100, ge=5, le=1000),
    latitude: float | None = Query(None, ge=-90.0, le=90.0),
    longitude: float | None = Query(None, ge=-180.0, le=180.0),
):
    if not waqi_client.configured and not cpcb_client.configured:
        raise HTTPException(
            status_code=503,
            detail="Set DATA_GOV_IN_API_KEY and/or WAQI_API_TOKEN in .env to enable live station leaderboards.",
        )

    cpcb_rows: list[dict[str, Any]] = []
    waqi_rows: list[dict[str, Any]] = []
    if scope == "india":
        if cpcb_client.configured:
            cpcb_raw = await cpcb_client.get_all_stations(wait_timeout=3.0)
            cpcb_rows = cpcb_client.to_station_rows(cpcb_raw)
        if not cpcb_rows and waqi_client.configured:
            waqi_rows = await waqi_client.get_india_stations()
    elif scope == "world":
        cpcb_task = (
            cpcb_client.get_all_stations(wait_timeout=2.0)
            if cpcb_client.configured
            else asyncio.sleep(0, result=[])
        )
        waqi_task = (
            waqi_client.get_world_stations()
            if waqi_client.configured
            else asyncio.sleep(0, result=[])
        )
        cpcb_raw, waqi_raw = await asyncio.gather(cpcb_task, waqi_task)
        if cpcb_raw:
            cpcb_rows = cpcb_client.to_station_rows(cpcb_raw)
        waqi_rows = list(waqi_raw) if isinstance(waqi_raw, list) else []
    elif scope == "nearby":
        if latitude is None or longitude is None:
            raise HTTPException(status_code=422, detail="latitude and longitude are required when scope=nearby.")
        pad = 0.25
        in_india = is_in_india_bbox(latitude, longitude)
        cpcb_task = (
            cpcb_client.get_stations_in_bounds(
                latitude - pad, longitude - pad, latitude + pad, longitude + pad, wait_timeout=2.0
            )
            if in_india and cpcb_client.configured
            else asyncio.sleep(0, result=[])
        )
        waqi_task = (
            waqi_client.get_stations_in_bounds(
                latitude - pad, longitude - pad, latitude + pad, longitude + pad
            )
            if waqi_client.configured
            else asyncio.sleep(0, result=[])
        )
        cpcb_raw, waqi_raw = await asyncio.gather(cpcb_task, waqi_task)
        if cpcb_raw:
            cpcb_rows = cpcb_client.to_station_rows(cpcb_raw)
        waqi_rows = list(waqi_raw) if isinstance(waqi_raw, list) else []
    else:
        cpcb_task = (
            cpcb_client.get_stations_in_bounds(18.88, 72.75, 19.30, 73.05, wait_timeout=2.0)
            if cpcb_client.configured
            else asyncio.sleep(0, result=[])
        )
        waqi_task = (
            waqi_client.get_stations_in_bounds(18.88, 72.75, 19.30, 73.05)
            if waqi_client.configured
            else asyncio.sleep(0, result=[])
        )
        cpcb_raw, waqi_raw = await asyncio.gather(cpcb_task, waqi_task)
        if cpcb_raw:
            cpcb_rows = cpcb_client.to_station_rows(cpcb_raw)
        waqi_rows = list(waqi_raw) if isinstance(waqi_raw, list) else []

    unique = _merge_station_lists(cpcb_rows, waqi_rows)
    if q and q.strip():
        needle = q.strip().lower()
        unique = [s for s in unique if needle in s["name"].lower()]

    cpcb_count = sum(1 for s in unique if s.get("source") == "cpcb_official")
    waqi_count = len(unique) - cpcb_count

    def _sort_score(s: dict[str, Any]) -> int:
        if sort_by == "in" and s.get("in_aqi") is not None:
            return int(s["in_aqi"])
        return int(s["us_aqi"])

    unique.sort(key=_sort_score, reverse=(sort == "worst"))
    sliced = unique[:limit]
    rows: list[dict[str, Any]] = []
    has_delayed = False
    for rank, s in enumerate(sliced, start=1):
        cat, color, _ = get_category(s["us_aqi"], scale="us")
        delayed = bool(s.get("is_delayed", False))
        if delayed:
            has_delayed = True
        rows.append(
            {
                "rank": rank,
                "name": s["name"],
                "latitude": s["latitude"],
                "longitude": s["longitude"],
                "us_aqi": s["us_aqi"],
                "category": cat,
                "color": color,
                "in_aqi": s.get("in_aqi"),
                "in_category": s.get("in_category"),
                "in_color": s.get("in_color"),
                "source": str(s.get("source") or "waqi"),
                "est_pm25_ug_m3": s["est_pm25_ug_m3"],
                "observed_at": s.get("observed_at"),
                "age_hours": s.get("age_hours"),
                "is_delayed": delayed,
            }
        )

    if cpcb_count > 0 and waqi_count > 0:
        lb_source = "cpcb_waqi_merged"
    elif cpcb_count > 0:
        lb_source = "cpcb_official"
    elif has_delayed:
        lb_source = "waqi_uid_fallback"
    elif scope == "world":
        lb_source = "waqi_world_sweep"
    else:
        lb_source = "waqi_map_bounds"

    return LeaderboardResponse(
        scope=scope,
        source=lb_source,
        total_active_stations=len(unique),
        cpcb_count=cpcb_count,
        waqi_count=waqi_count,
        has_delayed_data=has_delayed,
        stations=rows,
    )


@app.get("/cleanpath", response_model=CleanPathResponse)
async def get_cleanpath(
    start_lat: float = Query(..., ge=-90.0, le=90.0),
    start_lon: float = Query(..., ge=-180.0, le=180.0),
    end_lat: float = Query(..., ge=-90.0, le=90.0),
    end_lon: float = Query(..., ge=-180.0, le=180.0),
    mode: str = Query("walking", pattern="^(walking|cycling|driving)$"),
):
    if haversine_km(start_lat, start_lon, end_lat, end_lon) < 0.05:
        raise HTTPException(
            status_code=422,
            detail="Start and destination coordinates must be at least 50 meters apart.",
        )
    if mode not in MODE_VENTILATION_RATES_M3_HR:
        raise HTTPException(status_code=422, detail=f"Unsupported mode: {mode}")

    try:
        payload = await routing_service.compute_cleanpath(start_lat, start_lon, end_lat, end_lon, mode=mode)
    except UpstreamAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return CleanPathResponse(**payload)
