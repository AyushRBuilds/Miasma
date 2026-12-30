# Miasma

**AI-Powered Air Quality Forecaster & CleanPath Router**

Miasma is a full-stack air quality intelligence platform delivering **7-day multi-pollutant forecasts** (`PM2.5`, `PM10`, `NO2`, `SO2`, `O3`), **4-tier live Day-0 ground-station fusion** (`CPCB data.gov.in → OpenAQ v3 → WAQI → Open-Meteo CAMS`, including `CO` & `NH3` sub-indices), **dual `IN (CPCB)` / `US (EPA)` AQI & persona health guardrails**, **24-hour hourly trends**, **live station maps & rankings**, and a **split-pane CleanPath commute optimizer** (`FOSSGIS` foot/bike + `OSRM` driving profiles, dose-first ranking, and `Final Recommendation`).

---

## Architecture & Why `XGBoost (delta)`

```text
Miasa/
├── backend/         # Lean, TensorFlow-free FastAPI microservice + 35 pooled 12-city XGBoost (delta) models
├── frontend_react/  # React 18 + Vite 6 + Tailwind v4 + React-Leaflet + Recharts + Framer Motion
├── benchmarks/      # Reproducible STL-CNN-BiLSTM-AM vs. XGBoost study, Worli CSVs & plots
└── colab/           # 92-cell step-by-step Worli CPCB (2021–2025) Google Colab walkthrough
```

Rather than guessing a model, we benchmarked **`STL-CNN-BiLSTM-AM`** (Sreenivasulu & Rayalu, 2024) directly against **`XGBoost`** and **`Naive Persistence`** on strictly leak-free Mumbai Worli CPCB data (`2021–2025`):

- **Key finding:** On untouched `2025`, `XGBoost (delta)` achieved **`RMSE = 4.21 µg/m³` (`R² = 0.849`)** vs. **`4.84 µg/m³` (`R² = 0.800`)** for 3-seed `STL-CNN-BiLSTM-AM (delta)` and **`8.34 µg/m³`** for raw `STL-CNN-BiLSTM-AM`, while being deterministic, fast on CPU, and TensorFlow-free.
- **Full evidence & plots:** See [benchmarks/README.md](benchmarks/README.md).
- **Production dual-ensemble router:**
  - **India (`6..37.5°N, 67.5..98°E`):** `35/35` pooled **12-city India specialist** models (`backend/models/`, `39.56 MB`, wins `23/35` vs. Global on India-12 including all `PM10`).
  - **Rest of World:** `35/35` pooled **122-zone Global** models (`backend/models_global/`, `158.37 MB`, balanced across all 9 world regions, `195,078` rows, beats Naive on `35/35` globally with `R² = 0.72–0.90`).

*(Note: Training uses historical observed weather at `t+h` from Open-Meteo's archive; live serving injects Open-Meteo's 7-day weather forecast at `t+h`. For Indian locations, Day 0 resolves official `CPCB data.gov.in` stations first—preserving exact official NAQI sub-indices and pre-warming the cache on startup—then falls back to `OpenAQ v3` raw `µg/m³`, `WAQI`, and `Open-Meteo CAMS` (~40 km grid). Locations outside India skip `data.gov.in` and query `OpenAQ v3` + `WAQI` concurrently.)*

---

## Key Features & UI Views

1. **Overview** — Keyless light interactive air map across **any city in India (or worldwide)** with 8 metro quick pills (`Delhi`, `Mumbai`, `Bengaluru`, `Pune`, `Chennai`, `Kolkata`, `Hyderabad`, `Ahmedabad`), concentric AQI halos, toggleable frosted pollutant orbs (`Layers` popover), floating global search pill, semi-circular rainbow AQI gauge (`IN` / `US`), obsidian health action card, unified `Hourly | 7-Day AI` trend chart, circular **Air Flow Status** wind compass, and clickable 8-day forecast strip.
2. **Air Map** — Embedded pan-India live government stations map (`aqicn.org/maplet/india/` with `EN | HI` toggle & dynamic `Forecast This Area` sync) alongside the ranked station leaderboard.
3. **CleanPath** — Top 4-KPI summary strip + split-pane router comparing **Fastest Route** vs. **Cleanest / Alternative Route** using dedicated `FOSSGIS` `routed-foot` / `routed-bike` and `OSRM` `driving` profiles (with scaled driving fallback), arc-length sampling, midpoint-sorted `WAQI` `iaqi.pm25` / `NO2` IDW (else single-batch Open-Meteo CAMS), corridor road-class weighting (`[0.92, 1.15]`), dose-first ranking, anchored departure window, and an obsidian **`Final Recommendation`** card.
4. **Stations** — Live **`India`** (8-city concurrent sweep + broad bounds) and **`Nearby`** (`±0.25°` around whichever city you're viewing, with `@uid` delayed fallback flagged honestly) rankings sorted by `Most Polluted` or `Cleanest`.
5. **Health Care** — 4-persona guardrails (**Daily Commuters**, **Outdoor Athletes**, **Respiratory Sensitive**, **Children & Elderly**) aligned dynamically to either **`CPCB NAQI`** (`advisories`) or **`US EPA`** (`us_advisories`).
6. **Model Insights Drawer** — Exposes the Worli fair `2×2` benchmark CSV and live 35-model holdout metrics.

---

## Installation & Setup

### Prerequisites
- Python 3.10+
- Node.js 18+

### 1. Environment Variables
Copy `.env.example` to `.env` and optionally add free API keys for ground-station priority tiers (`DATA_GOV_IN_API_KEY`, `OPENAQ_API_KEY`, `WAQI_API_TOKEN`). Without keys, Miasma seamlessly falls back to keyless Open-Meteo CAMS:
```bash
cp .env.example .env
# DATA_GOV_IN_RESOURCE_ID=3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69
# DATA_GOV_IN_API_KEY=your_data_gov_in_key
# OPENAQ_API_KEY=your_openaq_key
# WAQI_API_TOKEN=your_waqi_token
```

### 2. Start the FastAPI Backend
```bash
pip install -r backend/requirements.txt

# (Optional) Re-fetch 12-city training data & retrain all 35 XGBoost models
python -m backend.training.fetch_training_data
python -m backend.training.train_xgboost

# Run the API server
python -m uvicorn backend.api_server:app --host 0.0.0.0 --port 8000
```
API docs are available at `http://localhost:8000/docs`.

### 3. Start the React Frontend
```bash
cd frontend_react
npm install
npm run dev
```
The app opens at `http://localhost:5173/`.

### 4. Run Tests
```bash
python -m pytest backend/tests -v
```

---

## API Reference

| Endpoint | Description |
|---|---|
| `GET /` | Health check, service version, loaded XGBoost model count |
| `GET /stations` | 8 Indian metro quick-select cities, 5 Mumbai reference zones, 35-model metadata, cached Worli benchmark CSV |
| `GET /geocode?q={query}` | Global Nominatim geocoding proxy (India viewbox bias) |
| `GET /current?latitude=&longitude=` | 4-tier Day-0 fusion (`CPCB Official → OpenAQ v3 → WAQI → Open-Meteo`), `IN` & `US` AQI (with `CO`/`NH3`), weather, `advisories` & `us_advisories` |
| `GET /forecast?latitude=&longitude=` | Day-0 live overwrite + Days 1–7 `XGBoost (delta)` forecast array (with `us_advisories`) |
| `GET /hourly?latitude=&longitude=` | Next 24-hour pollutant & dual AQI trajectory |
| `GET /leaderboard?scope=india\|nearby\|mumbai&sort=worst\|cleanest` | Pan-India (8-city concurrent sweep) & `Nearby` (`latitude`, `longitude`) live WAQI rankings |
| `GET /cleanpath?start_lat=&start_lon=&end_lat=&end_lon=&mode=walking` | Fastest vs. Cleanest `FOSSGIS`/`OSRM` GeoJSON routes, inhaled `µg PM2.5` tradeoff, departure timing & `final_recommendation` |

---

## Data Attribution
- Official Indian Ground Stations: [CPCB / data.gov.in](https://data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69)
- Global Raw Monitoring Feeds: [OpenAQ v3](https://openaq.org/)
- Live Monitoring Maplet & Leaderboard: [WAQI / AQICN](https://aqicn.org/)
- Air Quality & Weather: [Open-Meteo](https://open-meteo.com/) (CAMS atmospheric reanalysis & forecast)
- Routing & Geocoding: [FOSSGIS Routing](https://routing.openstreetmap.de/), [OSRM](https://project-osrm.org/) & [OpenStreetMap Nominatim](https://nominatim.org/)
- Benchmark Ground-Truth Data: Central Pollution Control Board (CPCB) India — Worli, Mumbai (2021–2025)
- AQI Standards: CPCB NAQI (incl. `CO` & `NH3`) & 2024 US EPA AQI breakpoints
