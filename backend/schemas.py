"""Pydantic v2 API response schemas for the Miasma FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    loaded_models: int
    global_loaded_models: int = 0
    expected_models: int
    model_architecture: str


class PollutantValues(BaseModel):
    pm2_5: float | None = None
    pm10: float | None = None
    no2: float | None = None
    so2: float | None = None
    o3: float | None = None
    co: float | None = None
    nh3: float | None = None


class WeatherSnapshot(BaseModel):
    at: float | None = Field(None, description="Air temperature (°C)")
    rh: float | None = Field(None, description="Relative humidity (%)")
    ws: float | None = Field(None, description="Wind speed (m/s)")
    wd: float | None = Field(None, description="Wind direction (degrees)")
    bp: float | None = Field(None, description="Surface pressure (hPa)")


class AQIAssessment(BaseModel):
    aqi: int
    category: str
    color: str
    dominant_pollutant: str | None = None
    dominant_pollutant_label: str | None = None
    health_impact: str
    sub_indices: dict[str, int]


class PersonaAdvisory(BaseModel):
    persona: str
    label: str
    risk_level: str
    headline: str
    guidance: list[str]
    mask_recommendation: str
    best_time_tip: str


class StationAttribution(BaseModel):
    name: str
    url: str
    distance_km: float
    reported_us_aqi: int | None = None
    backfilled_pollutants: list[str] = Field(default_factory=list)


class CurrentAirResponse(BaseModel):
    latitude: float
    longitude: float
    observed_at: str
    source: str
    station_info: StationAttribution | None = None
    raw_pollutants_ug_m3: PollutantValues
    aqi_assessment: AQIAssessment
    us_aqi_assessment: AQIAssessment
    weather: WeatherSnapshot
    advisories: list[PersonaAdvisory]
    us_advisories: list[PersonaAdvisory] = Field(default_factory=list)


class ForecastDay(BaseModel):
    day_offset: int
    date: str
    is_live: bool
    source: str
    raw_pollutants_ug_m3: PollutantValues
    aqi_assessment: AQIAssessment
    us_aqi_assessment: AQIAssessment
    advisories: list[PersonaAdvisory]
    us_advisories: list[PersonaAdvisory] = Field(default_factory=list)
    weather: WeatherSnapshot


class ForecastResponse(BaseModel):
    latitude: float
    longitude: float
    observed_at: str
    source: str = "live_open_meteo"
    station_info: StationAttribution | None = None
    model_architecture: str
    forecast: list[ForecastDay]


class GeocodeResult(BaseModel):
    display_name: str
    latitude: float
    longitude: float
    type: str


class GeocodeResponse(BaseModel):
    query: str
    results: list[GeocodeResult]


class RouteSample(BaseModel):
    latitude: float
    longitude: float
    pm25_ug_m3: float | None = None


class RouteOption(BaseModel):
    id: str
    label: str
    geometry: dict[str, Any]
    distance_km: float
    duration_min: float
    avg_pm25_ug_m3: float
    avg_no2_ug_m3: float | None = None
    corridor_factor: float = 1.0
    highway_pct: float = 0.0
    inhaled_pm25_ug: float
    samples: list[RouteSample]


class BestDepartureHour(BaseModel):
    hour_label: str
    time: str
    pm25_ug_m3: float
    is_best: bool = False


class BestDeparture(BaseModel):
    hour_label: str
    time: str
    pm25_ug_m3: float
    current_pm25_ug_m3: float
    current_inhaled_ug: float | None = None
    projected_inhaled_ug: float | None = None
    saving_pct: float
    hours_from_now: int
    anchored_to_waqi: bool = False
    summary: str
    hourly_pm25_window: list[BestDepartureHour] = Field(default_factory=list)


class FinalRecommendation(BaseModel):
    recommended_route_id: str
    recommended_route_label: str
    headline: str
    reason: str
    mask_or_mode_tip: str
    projected_inhaled_ug: float
    total_saving_vs_fastest_now_ug: float


class RouteTradeoff(BaseModel):
    routes_distinct: bool
    exposure_saved_ug: float
    exposure_saved_pct: float
    extra_duration_min: float
    extra_distance_km: float
    pm25_source: str = "open_meteo_cams"
    routing_profile: str = "osrm_driving"
    stations_used: int = 0
    exact_pm25_stations: int = 0
    best_departure: BestDeparture | None = None
    final_recommendation: FinalRecommendation | None = None
    data_note: str


class HourlyPoint(BaseModel):
    time: str
    hour_label: str
    raw_pollutants_ug_m3: PollutantValues
    aqi_assessment: AQIAssessment
    us_aqi_assessment: AQIAssessment


class HourlyResponse(BaseModel):
    latitude: float
    longitude: float
    observed_at: str
    source: str
    hours: list[HourlyPoint]


class LeaderboardStation(BaseModel):
    rank: int
    name: str
    latitude: float
    longitude: float
    us_aqi: int
    category: str
    color: str
    in_aqi: int | None = None
    in_category: str | None = None
    in_color: str | None = None
    source: str = "waqi"
    est_pm25_ug_m3: float | None = None
    observed_at: str | None = None
    age_hours: float | None = None
    is_delayed: bool = False


class LeaderboardResponse(BaseModel):
    scope: str
    source: str
    total_active_stations: int
    cpcb_count: int = 0
    waqi_count: int = 0
    has_delayed_data: bool = False
    stations: list[LeaderboardStation]


class CleanPathResponse(BaseModel):
    mode: str
    ventilation_rate_m3_hr: float
    fastest_route: RouteOption
    cleanest_route: RouteOption
    tradeoff: RouteTradeoff
