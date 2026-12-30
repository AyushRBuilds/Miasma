"""Centralized configuration for the Miasma FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
GLOBAL_MODELS_DIR = BASE_DIR / "models_global"
BENCHMARKS_PLOTS_DIR = PROJECT_ROOT / "benchmarks" / "plots"
INDIA_BBOX: tuple[float, float, float, float] = (6.0, 67.5, 37.5, 98.0)


def is_in_india_bbox(lat: float, lon: float) -> bool:
    lat_min, lon_min, lat_max, lon_max = INDIA_BBOX
    return lat_min <= lat <= lat_max and lon_min <= lon <= lon_max


def _load_dotenv_file(env_path: Path) -> None:
    """Minimal stdlib .env loader (does not override variables already set in os.environ)."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv_file(PROJECT_ROOT / ".env")

TIMEZONE = "Asia/Kolkata"
POLLUTANTS: tuple[str, ...] = ("pm2_5", "pm10", "no2", "so2", "o3")
POLLUTANT_LABELS: dict[str, str] = {
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "no2": "NO2",
    "so2": "SO2",
    "o3": "O3",
    "co": "CO",
    "nh3": "NH3",
}
HORIZONS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)

# 5 diverse Mumbai reference zones spanning coastal, central-business, island, and suburban areas.
MUMBAI_ZONES: list[dict[str, object]] = [
    {
        "id": "worli",
        "name": "Worli",
        "description": "Coastal residential & arterial traffic corridor (matches CPCB Worli benchmark)",
        "latitude": 19.0176,
        "longitude": 72.8179,
    },
    {
        "id": "bkc",
        "name": "Bandra Kurla Complex (BKC)",
        "description": "Central commercial & high-density commuter hub",
        "latitude": 19.0653,
        "longitude": 72.8687,
    },
    {
        "id": "colaba",
        "name": "Colaba",
        "description": "Southern coastal tip with strong marine breeze dispersion",
        "latitude": 18.9067,
        "longitude": 72.8147,
    },
    {
        "id": "borivali",
        "name": "Borivali",
        "description": "Northern suburban belt adjacent to Sanjay Gandhi National Park",
        "latitude": 19.2307,
        "longitude": 72.8567,
    },
    {
        "id": "powai",
        "name": "Powai",
        "description": "Inland lake & hill basin with distinct thermal inversion patterns",
        "latitude": 19.1176,
        "longitude": 72.9060,
    },
]

# Additional diverse Indian cities pooled into multi-city XGBoost (delta) training.
INDIA_EXTRA_ZONES: list[dict[str, object]] = [
    {"id": "delhi", "name": "Delhi", "description": "Indo-Gangetic plain winter-inversion regime", "latitude": 28.6139, "longitude": 77.2090},
    {"id": "bengaluru", "name": "Bengaluru", "description": "Deccan plateau moderate urban regime", "latitude": 12.9716, "longitude": 77.5946},
    {"id": "pune", "name": "Pune", "description": "Western inland valley", "latitude": 18.5204, "longitude": 73.8567},
    {"id": "chennai", "name": "Chennai", "description": "East-coast marine regime", "latitude": 13.0827, "longitude": 80.2707},
    {"id": "kolkata", "name": "Kolkata", "description": "Eastern humid delta & winter haze", "latitude": 22.5726, "longitude": 88.3639},
    {"id": "hyderabad", "name": "Hyderabad", "description": "Southern inland plateau", "latitude": 17.3850, "longitude": 78.4867},
    {"id": "ahmedabad", "name": "Ahmedabad", "description": "Semi-arid western dust regime", "latitude": 23.0225, "longitude": 72.5714},
]

TRAINING_ZONES: list[dict[str, object]] = MUMBAI_ZONES + INDIA_EXTRA_ZONES

# Pan-India quick-select cities shown in the top strip (first zone = Mumbai Worli).
INDIA_CITIES: list[dict[str, object]] = [
    {"id": "delhi", "name": "Delhi", "description": "Indo-Gangetic plain winter-inversion regime", "latitude": 28.6139, "longitude": 77.2090},
    {"id": "mumbai", "name": "Mumbai", "description": "Coastal megacity (Worli CPCB benchmark)", "latitude": 19.0176, "longitude": 72.8179},
    {"id": "bengaluru", "name": "Bengaluru", "description": "Deccan plateau moderate urban regime", "latitude": 12.9716, "longitude": 77.5946},
    {"id": "pune", "name": "Pune", "description": "Western inland valley", "latitude": 18.5204, "longitude": 73.8567},
    {"id": "chennai", "name": "Chennai", "description": "East-coast marine regime", "latitude": 13.0827, "longitude": 80.2707},
    {"id": "kolkata", "name": "Kolkata", "description": "Eastern humid delta & winter haze", "latitude": 22.5726, "longitude": 88.3639},
    {"id": "hyderabad", "name": "Hyderabad", "description": "Southern inland plateau", "latitude": 17.3850, "longitude": 78.4867},
    {"id": "ahmedabad", "name": "Ahmedabad", "description": "Semi-arid western dust regime", "latitude": 23.0225, "longitude": 72.5714},
]

# City bounding boxes swept concurrently for the fallback WAQI India leaderboard.
INDIA_CITY_BOUNDS: list[tuple[float, float, float, float]] = [
    (28.40, 76.84, 28.88, 77.35),  # Delhi NCR
    (18.88, 72.75, 19.30, 73.05),  # Mumbai
    (12.80, 77.45, 13.15, 77.78),  # Bengaluru
    (18.42, 73.73, 18.65, 73.98),  # Pune
    (12.90, 80.12, 13.22, 80.35),  # Chennai
    (22.42, 88.24, 22.68, 88.48),  # Kolkata
    (17.25, 78.30, 17.56, 78.62),  # Hyderabad
    (22.90, 72.45, 23.15, 72.70),  # Ahmedabad
]

# Macro-regions swept concurrently for the live World station leaderboard (~3,100+ WAQI stations).
WORLD_REGION_BOUNDS: list[tuple[float, float, float, float]] = [
    (15.0, -130.0, 60.0, -60.0),   # North America
    (-55.0, -82.0, 12.0, -34.0),   # South America
    (35.0, -11.0, 65.0, 32.0),     # Europe
    (18.0, 98.0, 53.0, 146.0),     # East Asia
    (-10.0, 92.0, 24.0, 128.0),    # Southeast Asia
    (6.0, 66.0, 37.0, 98.0),       # South Asia
    (12.0, 25.0, 40.0, 63.0),      # Middle East & North Africa
    (-35.0, -18.0, 15.0, 52.0),    # Sub-Saharan Africa
    (-48.0, 110.0, -10.0, 179.0),  # Oceania
]

# External keyless APIs
OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_ARCHIVE_WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
WAQI_BASE_URL = os.getenv("WAQI_BASE_URL", "https://api.waqi.info").rstrip("/")
WAQI_API_TOKEN = os.getenv("WAQI_API_TOKEN", "").strip()
WAQI_MAX_STATION_DISTANCE_KM = float(os.getenv("WAQI_MAX_STATION_DISTANCE_KM", "25.0"))
OPENAQ_BASE_URL = os.getenv("OPENAQ_BASE_URL", "https://api.openaq.org/v3").rstrip("/")
OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY", "").strip()
DATA_GOV_IN_BASE_URL = os.getenv("DATA_GOV_IN_BASE_URL", "https://api.data.gov.in/resource").rstrip("/")
DATA_GOV_IN_RESOURCE_ID = os.getenv("DATA_GOV_IN_RESOURCE_ID", "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69").strip()
DATA_GOV_IN_API_KEY = os.getenv("DATA_GOV_IN_API_KEY", "").strip()
OSRM_BASE_URL = os.getenv("OSRM_BASE_URL", "https://router.project-osrm.org").rstrip("/")
OSRM_FOOT_BASE_URL = os.getenv("OSRM_FOOT_BASE_URL", "https://routing.openstreetmap.de/routed-foot").rstrip("/")
OSRM_BIKE_BASE_URL = os.getenv("OSRM_BIKE_BASE_URL", "https://routing.openstreetmap.de/routed-bike").rstrip("/")
NOMINATIM_BASE_URL = os.getenv("NOMINATIM_BASE_URL", "https://nominatim.openstreetmap.org").rstrip("/")
NOMINATIM_USER_AGENT = os.getenv(
    "NOMINATIM_USER_AGENT",
    "MiasmaMumbaiAQ/1.0 (https://github.com/local-miasma-project)",
)

# Runtime & caching
HTTP_TIMEOUT_SECONDS = float(os.getenv("HTTP_TIMEOUT_SECONDS", "12.0"))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "600"))
GEOCODE_CACHE_TTL_SECONDS = int(os.getenv("GEOCODE_CACHE_TTL_SECONDS", "3600"))
ROUTE_CACHE_TTL_SECONDS = int(os.getenv("ROUTE_CACHE_TTL_SECONDS", "300"))
MODEL_LOADING_MODE = os.getenv("MODEL_LOADING_MODE", "eager").strip().lower()
GLOBAL_MODEL_CACHE_SIZE = max(1, int(os.getenv("GLOBAL_MODEL_CACHE_SIZE", "7")))

_raw_cors = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
CORS_ORIGINS: list[str] = [o.strip() for o in _raw_cors.split(",") if o.strip()]

# Documented inhalation rates (m^3/hr) for CleanPath PM2.5 exposure estimates
MODE_VENTILATION_RATES_M3_HR: dict[str, float] = {
    "walking": 1.6,
    "cycling": 2.5,
    "driving": 0.6,  # Accounts for typical closed-cabin / AC partial filtration factor
}
