<div align="center">

<img src="docs/assets/miasma-logo-circle.png" alt="Miasma Logo" width="116" height="116" />

# Miasma

**AI-Powered Air Quality Forecaster & CleanPath Commute Router**

*Real-time ground-station fusion · 70 regional `XGBoost-Direct-Delta` models · Installable Progressive Web App (PWA)*

[![Live App](https://img.shields.io/badge/Live_App-miasma--five.vercel.app-051F20?style=for-the-badge&logo=vercel&logoColor=F8E347)](https://miasma-five.vercel.app)
[![Live API](https://img.shields.io/badge/API-miasma--api.onrender.com-105243?style=for-the-badge&logo=fastapi&logoColor=DAF1DE)](https://miasma-api.onrender.com)
[![Models](https://img.shields.io/badge/Models-70_XGBoost_(Delta)-0B6E4F?style=for-the-badge)](backend/models/meta.json)
[![Frontend](https://img.shields.io/badge/Frontend-React_18_+_Vite_PWA-163832?style=for-the-badge&logo=react&logoColor=DAF1DE)](frontend_react)
[![Python](https://img.shields.io/badge/Python-3.11+-051F20?style=for-the-badge&logo=python&logoColor=F8E347)](Dockerfile)

[Architecture](#-system-architecture) ·
[Data & Fallback Chains](#-live-data-fusion--fallback-chains) ·
[PWA & Deployment](#-cloud-deployment--pwa-precaching-architecture) ·
[Model Showdown Tutorial](#-model-showdown-tutorial-stl-cnn-bilstm-am-vs-xgboost-delta) ·
[The Math](#-the-mathematics-behind-miasma) ·
[Quick Start](#-quick-start-5-minutes) ·
[API Reference](#-api-reference)

</div>

---

## What is Miasma?

**Miasma** is a full-stack air-quality intelligence platform designed for both **everyday commuters** and **ML researchers**. It combines live government monitoring stations with **70 trained `XGBoost-Direct-Delta` models** (`35` India-12 specialist + `35` Global-122 models) to deliver:

- **Live Day-0 fusion** across official **CPCB (`data.gov.in`)**, **OpenAQ v3**, **WAQI / AQICN**, and **Open-Meteo CAMS** — including partial-station backfill so a station publishing only `O₃`/`CO` never hides `PM2.5` or `PM10`.
- **7-day multi-pollutant AI forecasts** (`PM2.5`, `PM10`, `NO₂`, `SO₂`, `O₃`) anchored directly to today's live reading.
- **Dual `IN · CPCB NAQI` and `US · EPA (2024)` scales** across every card, gauge, map halo, and health advisory.
- **CleanPath exposure-aware commute routing** comparing **Fastest** vs. **Cleanest** walking, cycling, and driving corridors by **inhaled `µg PM2.5` lung dose** instead of distance alone.
- **Installable Progressive Web App (PWA)** for Android and iPhone (iOS) with instant app-shell precaching and strictly live (`NetworkOnly`) air-quality telemetry.

| View / Tab | What You Can Do |
|---|---|
| **Showcase** | Botanical landing overview highlighting live telemetry, dual AQI scales, and system pillars. |
| **Overview** | Interactive Leaflet air map for any city worldwide, 8 Indian metro pills, concentric AQI halos, floating pollutant orbs, expandable full-screen map, rainbow AQI gauge, `Hourly \| 7-Day AI` trend chart, wind compass, and clickable 8-day forecast strip. |
| **Air Map** | Embedded live government station map (`aqicn.org/maplet/india/` with `EN \| HI` toggle) paired with the ranked live station leaderboard. |
| **CleanPath** | Split-pane route optimizer (`FOSSGIS` foot/bike + `OSRM` driving) estimating corridor-weighted inhaled `PM2.5` dose, best departure window, and a `Final Recommendation`. |
| **Stations** | Full live **India**, **World** (`3,500+` stations), and **Nearby** (`±0.25°`) station explorer with expandable map, search, and `Worst \| Cleanest` sorting. |
| **Health Care** | 4 persona action plans (**Daily Commuters**, **Outdoor Athletes**, **Respiratory Sensitive**, **Children & Elderly**) dynamically aligned to `CPCB` or `US EPA` thresholds. |
| **Insights Drawer** | Inspects the saved Worli fair `2×2` benchmark CSV and live model holdout metrics right inside the app. |

---

## 🏗️ System Architecture

Miasma separates **heavy offline research** (`benchmarks/`, `colab/`) from a **lean, TensorFlow-free production runtime** (`backend/` + `frontend_react/`). Here is the complete flow from raw atmospheric datasets to a user's phone or browser:

```mermaid
flowchart TB
    subgraph Offline["1. Offline Research and Training"]
        WCSV["CPCB Worli Exports 2021-2025 (benchmarks/raw_data)"]
        OMARCH["Open-Meteo CAMS + Weather Archive 2022-2026"]
        BENCH["Fair 2x2 Showdown (benchmarks/) STL-CNN-BiLSTM-AM vs XGBoost"]
        TIND["India-12 Trainer (backend/training/) 12 zones, 5 pollutants x 7 horizons"]
        TGLB["Global-122 Trainer (195,078 rows) 9 world regions, 35 models"]
        WCSV --> BENCH
        OMARCH --> TIND
        OMARCH --> TGLB
        BENCH -. "Winner: XGBoost-Direct-Delta" .-> TIND
    end

    subgraph Artifacts["2. Serialized Model Registry (No TensorFlow)"]
        MIND["backend/models/ 35 .joblib (39.58 MB)"]
        MGLB["backend/models_global/ 35 .joblib (158.40 MB)"]
        TIND --> MIND
        TGLB --> MGLB
    end

    subgraph Backend["3. FastAPI Backend on Render Free (512 MB Docker)"]
        API["FastAPI v2.2.0 (backend/api_server.py)"]
        ROUTER{"Inside India BBox? 6-37.5 N, 67.5-98 E"}
        WARM["Warm RAM: 35 India-12 Models"]
        LRU["Bounded LRU Cache: 7 Global-122 Models"]
        FUSE["Live Day-0 Fusion + 39-Feature Builder"]
        AQI["Dual AQI Engine (CPCB NAQI and US EPA 2024)"]
        CP["CleanPath Engine (IDW + Road Factor + Lung Dose)"]
        MIND --> WARM
        MGLB --> LRU
        API --> ROUTER
        ROUTER -- "Yes" --> WARM
        ROUTER -- "No" --> LRU
        WARM --> FUSE
        LRU --> FUSE
        FUSE --> AQI
        API --> CP
    end

    subgraph Frontend["4. React 18 + Vite 6 PWA on Vercel CDN"]
        UI["Overview, Air Map, CleanPath, Stations, Health Care"]
        SW["Workbox sw.js: Precache Shell + NetworkOnly API"]
        UI <--> SW
    end

    Users["Desktop, Android & iOS Users (Standalone PWA)"]

    Users <-->|"HTTPS Static Assets"| Frontend
    SW -->|"Live JSON (75s Cold-Start Timeout)"| API
```

### Dual-Ensemble Geographic Routing

| Ensemble | Region Covered | Training Zones | On-Disk Size | RAM Policy (Render Free) | `R²` Range (`t+1..t+7`) | Beats Naive? |
|---|---|---:|---:|---|---:|:---:|
| **India-12 Specialist** (`backend/models/`) | `6.0–37.5°N, 67.5–98.0°E` | 12 Indian zones (5 Mumbai + 7 metros) | `39.58 MB` | Always warm at startup | `0.474 – 0.901` | **35 / 35** |
| **Global-122** (`backend/models_global/`) | Rest of World | 122 balanced zones (9 regions, `195,078` rows) | `158.40 MB` | Lazy LRU (`max 7` loaded) | `0.724 – 0.896` | **35 / 35** |

On the **India-12** holdout subset (`2026-06-24` onward, `2,160` samples/horizon), the **India-12 specialist beats Global-122 on `23 / 35`** slots (including every `PM10` horizon), while **Global-122** generalizes across Europe, the Americas, East/Southeast Asia, Africa, Middle East, and Oceania.

---

## 🔄 Live Data Fusion & Fallback Chains

Real-world air-quality APIs are messy: government sensors occasionally go partial (e.g. reporting only `O₃` and `CO`), free-tier shared cloud IPs hit `429` rate limits, and geocoders intermittently return `502`. Miasma uses **explicit, layered fallback chains** so the app degrades gracefully instead of showing misleading blanks:

```mermaid
flowchart LR
    REQ["Request: lat, lon"]

    subgraph AQ["Day-0 Pollutant Fusion Chain"]
        BOX{"India BBox?"}
        CPCB["1. CPCB data.gov.in (3s timeout)"]
        FULL{"All 5 core pollutants present?"}
        OAQ["2. OpenAQ v3 (raw ug/m3)"]
        WAQI["3. WAQI / AQICN Station"]
        MERGE["Merge Missing Fields (_merge_station_readings)"]
        OMCAMS["4. Open-Meteo CAMS (~40 km grid)"]

        BOX -- "Yes" --> CPCB
        CPCB --> FULL
        FULL -- "Yes" --> OUT_AQ["Fused Day-0 Anchor"]
        FULL -- "No / Timeout" --> OAQ
        FULL -- "No / Timeout" --> WAQI
        BOX -- "No" --> OAQ
        BOX -- "No" --> WAQI
        OAQ --> MERGE
        WAQI --> MERGE
        MERGE --> OMCAMS
        OMCAMS --> OUT_AQ
    end

    subgraph WX["Weather Chain (30-min cache)"]
        OMWX["1. Open-Meteo Forecast (Retry-After aware)"]
        METNO["2. MET Norway Locationforecast 2.0 (Keyless ~9d backup)"]
        OMWX -- "429 / Timeout" --> METNO
    end

    subgraph GEO["Geocoding Chain"]
        NOM["1. Nominatim (OSM)"]
        PHO["2. Photon (Komoot)"]
        OMGEO["3. Open-Meteo Geocoding"]
        NOM -- "502 / Rate limit" --> PHO
        PHO -- "Fail" --> OMGEO
    end

    subgraph ROUTE["CleanPath Routing"]
        FOSS["FOSSGIS routed-foot / routed-bike"]
        OSRM["OSRM driving (fallback w/ scaling)"]
        FOSS -- "Unavailable" --> OSRM
    end

    REQ --> BOX
    REQ --> OMWX
    REQ --> NOM
    REQ --> FOSS
```

> **Why partial-station merging matters:** If an official CPCB station reports only `O₃` and `CO` during an outage, trusting it alone would paint a false `"Good"` AQI and hide `PM2.5`/`PM10`/`NO₂`. `_merge_station_readings()` preserves official values while backfilling missing pollutants from `OpenAQ v3` and `WAQI` first, then `Open-Meteo CAMS` last.

---

## ☁️ Cloud Deployment & PWA Precaching Architecture

Miasma runs on a **free Split Cloud Architecture** (Render Free Docker + Vercel Global CDN) with a carefully engineered **Progressive Web App (PWA)** caching strategy:

```mermaid
flowchart TB
    subgraph Client["User Device (Browser / Installed Standalone PWA)"]
        APP["React App Shell (HTML, JS, CSS, Icons)"]
        SW["Service Worker: sw.js (Workbox, autoUpdate)"]
        APP <--> SW
    end

    subgraph Vercel["Vercel Global Edge CDN (frontend_react/dist)"]
        SHELL["index.html & sw.js (Cache-Control: no-cache)"]
        ASSETS["/assets/* & /icons/* (immutable, 1 year)"]
        MAN["manifest.webmanifest (application/manifest+json)"]
    end

    subgraph External["Third-Party Tiles & Fonts"]
        FONTS["Google Fonts (CSS: SWR, Webfonts: CacheFirst 365d)"]
        TILES["OSM Map Tiles (SWR, max 120 tiles / 7d)"]
    end

    subgraph Render["Render Free Container (512 MB RAM, 1 worker)"]
        INIT["Startup: Load 35 India-12 Models (~220 MB RAM)"]
        LRU["On-Demand LRU: max 7 Global-122 Models (~270-310 MB peak)"]
        INIT --> LRU
    end

    SW -- "Precache 22 shell files (~1.17 MiB)" --> SHELL
    SW -- "Precache / Update" --> ASSETS
    Client --> MAN
    SW --> FONTS
    SW --> TILES
    SW -- "NetworkOnly (NEVER cache live AQI!)" --> Render
```

### Why `NetworkOnly` for API Routes?

It is tempting to put `StaleWhileRevalidate` or `NetworkFirst` on backend API routes, **but for a live air-quality and health-advisory app, stale data is dangerous**. A cached `"Good"` reading from yesterday could mislead an asthma patient during today's haze spike while the UI still says **`LIVE`**.

| Resource | Workbox Strategy | Reason |
|---|---|---|
| **App Shell** (`HTML`, `JS`, `CSS`, `icons`, `manifest`) | **Precache** (`22` entries, `~1.17 MiB`) | Opens instantaneously on repeat launches and installed home-screen icons. |
| **Backend API** (`*.onrender.com`, `/api/*`, `localhost:8000`) | **`NetworkOnly`** | Guarantees live AQI numbers and health guidance are never silently stale. |
| **Google Fonts (webfonts)** | **`CacheFirst`** (`30` files, `365d`) | Font binaries never change. |
| **Google Fonts CSS & OSM tiles** | **`StaleWhileRevalidate`** (`120` tiles, `7d`) | Smooth map panning with periodic background freshness. |

> **Render Free cold starts:** Containers sleep after 15 minutes of inactivity and wake in `~45–50s`. Miasma's frontend uses a **`75,000 ms` timeout** (`src/api/client.js`) and swaps the spinner message after `5s` to *"Waking up live server (~45s on first load)..."* so users never hit a premature timeout error. See [DEPLOY.md](DEPLOY.md) for exact step-by-step Render + Vercel instructions.

---

## 📊 Model Showdown Tutorial: `STL-CNN-BiLSTM-AM` vs. `XGBoost (delta)`

*New to machine learning or time-series forecasting? This section walks through exactly **how** we evaluated two completely different model families, **what** the numbers mean, and **why** we chose `XGBoost-Direct-Delta` for production.*

### Step 1 — Understand the Question & Baseline

Our first prototype reproduced a published deep-learning hybrid paper:

> Sreenivasulu & Rayalu (2024), *"Enhanced PM2.5 prediction in Delhi using a novel optimized STL-CNN-BiLSTM-AM hybrid model"*, *Asian Journal of Atmospheric Environment* 18:25.

While inspecting the paper, we noticed two major scientific gaps:
1. It **never compared against `XGBoost`** or even **`Naive Persistence`** (the simple rule: *"tomorrow's PM2.5 will equal today's PM2.5"*).
2. In real forecasting, **if your complex AI model cannot beat Naive Persistence (`y[t-1]`), it isn't actually adding skill** — it is just copying yesterday badly!

### Step 2 — Read the Three Metrics in Plain English

| Metric | Question It Answers | Good Direction | Ideal Value |
|---|---|---|---|
| **RMSE** (`µg/m³`) | *"How big is a typical error, punishing big misses harder?"* | **Lower** than Naive | `0.0` |
| **MAE** (`µg/m³`) | *"On an average day, how many `µg/m³` off are we?"* | **Lower** than Naive | `0.0` |
| **R²** (0 to 1) | *"How much of the day-to-day ups & downs did the model explain?"* | **Higher** than Naive | `1.0` |

> **Rule of thumb:** If `Naive RMSE = 4.08`, you want your model **below `4.08`** (`kam`) and its `R²` **above `0.858`** (`zyada`).

### Step 3 — Discover the Secret: Raw Target vs. Delta Target (and 2025's Regime Shift)

Before running the showdown, we inspected our cleaned CPCB **Worli, Mumbai** daily `PM2.5` data (`2021–2025`):

| Split | Days | Mean (`µg/m³`) | Std (`µg/m³`) | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| Train (`2021–2024`) | 1,461 | 38.75 | **29.10** | 3.07 | 29.13 | 191.50 |
| Test (`2025`) | 364 | 43.19 | **10.84** | 26.99 | 38.71 | 90.15 |

Notice that **2025 had `2.68×` lower variance** and a much higher floor (`27` vs. `3 µg/m³`).
- **Raw-target models** (`predict y_t directly`) get pulled toward historical `2021–2024` extremes — failing under regime shift.
- **Delta-target models** (`predict Δ = y_t - y_{t-1}`, then add it to today's actual reading) immediately adapt to the new baseline! That single change cut error by **~38–42% for BOTH architectures**.

### Step 4 — The Strictly Leak-Free `2×2` Showdown

To eliminate **test-set peeking** (early stopping on the test year artificially inflates accuracy!), every model followed the exact same protocol:

1. Train on **`2021–2023`** (`1,081` days)
2. Early-stop / tune strictly on **`2024`** (`366` days)
3. Refit on **`2021–2024`** (`1,447` days)
4. Evaluate **once** on untouched **`2025`** (`364` all days / `323` sensor-measured-only days), using the identical `7 × 16` past input window.

| Model | `val_2024` RMSE | `test_2025` All RMSE | `test_2025` MAE | `test_2025` R² | `test_2025` Meas (323d) RMSE | Notes |
|---|---:|---:|---:|---:|---:|---|
| **Naive Persistence (`y[t-1]`)** | 8.6733 | **4.0773** | **2.0084** | **0.8581** | **4.3253** | Hard baseline to beat at `t+1` |
| **XGBoost (delta, `7×16`)** | **8.3506** | **4.2120** | **2.5420** | **0.8486** | **4.4438** | Winner (`118` trees, deterministic) |
| **Blend 50/50 (`XGB-d + Hybrid-d`)** | **8.2793** | 4.3085 | 2.6956 | 0.8416 | 4.5224 | Best on normal year `2024` |
| **STL-CNN-BiLSTM-AM (delta, 3-seed avg)** | 8.3560 | 4.8401 | 3.3094 | 0.8000 | 5.0266 | `0.68 µg/m³` swing across seeds |
| **XGBoost (raw, `7×16`)** | 13.4817 | 6.7863 | 4.9017 | 0.6069 | 7.0380 | Hurt by `2025` shift |
| **STL-CNN-BiLSTM-AM (raw, 3-seed avg)** | 11.7330 | 8.3448 | 6.5043 | 0.4056 | 8.5057 | Hurt by shift + no peeking |
| *`[ref]` Saved v1 Hybrid (raw, 2025-ES)* | — | *5.9452* | *4.2941* | *0.6983* | *6.1985* | *Inflated `+2.40` by 2025 early-stopping* |

![Fair 2x2 Showdown — XGBoost vs STL-CNN-BiLSTM-AM vs Naive](benchmarks/plots/xgb_vs_hybrid_2x2_showdown.png)

### Step 5 — What Happens Across All 7 Days (`t+1` to `t+7`)?

On single-station past-only data (`2025`), persistence is tough to beat 1 day ahead, **but over Days 2–7 weather dynamics take over**. When we added **future 7-day meteorological forecasts (`AT, RH, WS, WD, BP`)** and pooled multiple zones together, **`XGBoost-Direct-Delta` beat Naive Persistence on `35 / 35` models** — across the Mumbai 5-zone prototype, the **12-city India specialist**, **AND** the **122-zone Global ensemble**!

![Production XGBoost (delta) RMSE Reduction Heatmap vs Naive Persistence](benchmarks/plots/xgb_prod_heatmap_improvement.png)

| Production 5-Zone Prototype Plots (`benchmarks/plots/`) |
|:---:|
| ![R2 Across t+1 to t+7](benchmarks/plots/xgb_prod_35models_r2.png) |
| ![RMSE Across t+1 to t+7](benchmarks/plots/xgb_prod_35models_rmse.png) |
| *Note: These two saved figures show the initial 5-zone Mumbai prototype holdout (`35/35` wins vs. Naive). The live production server upgrades this same architecture to **India-12** (`35/35` wins, `R² = 0.474–0.901`) and **Global-122** (`35/35` wins, `R² = 0.724–0.896`).* |

### Step 6 — Why We Chose `XGBoost-Direct-Delta` Over the Neural Hybrid

| Factor | `XGBoost-Direct-Delta` ✅ | `STL-CNN-BiLSTM-AM` |
|---|---|---|
| **Accuracy on `~1.4k` daily rows** | **`4.21` RMSE** on untouched `2025` (tied on `2024`) | `4.84` RMSE (`0.68` seed variance) |
| **Scaling to `5 pollutants × 7 horizons`** | Trains all `35` models in seconds on CPU | Hours of GPU tuning per station |
| **Missing sensor readings (`NaN`)** | Native sparsity-aware branching | Needs full interpolation + scaling |
| **Cloud hosting (Render `512 MB`)** | Tiny `.joblib`, `<1 ms` inference, **no TensorFlow** | Heavy TF/Keras runtime (`~500 MB+`) |
| **Explainability** | Built-in gain importance & exact **TreeSHAP** | Slow permutation sweeps |
| **When to pick Deep Learning instead** | — | Massive hourly datasets (`35k+` rows/station) or `50/50` ensemble blends |

<details>
<summary><b>🔬 Explore the Earlier Deep-Learning Study Plots & Ablations (Paper Baseline)</b></summary>

#### Original Deep-Learning Baseline & Attention Ablation (`metrics_summary.csv`, raw target, Worli 2025)

| Model | RMSE (`µg/m³`) | MAE (`µg/m³`) | R² |
|---|---:|---:|---:|
| Naive (Persistence) | **4.0773** | **2.0084** | **0.8581** |
| STL-CNN-BiLSTM-AM (saved v1) | 5.9452 | 4.2941 | 0.6983 |
| BiLSTM | 6.9765 | 5.0250 | 0.5846 |
| LSTM | 7.1095 | 5.3872 | 0.5686 |
| CNN-BiLSTM | 7.7455 | 5.7624 | 0.4879 |
| STL-CNN-BiLSTM (no AM) | 7.7954 | 5.4099 | 0.4813 |
| CNN | 9.1595 | 6.9388 | 0.2839 |

- **Causal STL Decomposition (`2021–2024` train split):**
  ![Fig 2 — STL Decomposition](benchmarks/plots/fig2_stl_decomposition.png)
- **Permutation Feature Importance (ΔRMSE on 2025):**
  ![Fig 5 — Feature Importance](benchmarks/plots/fig5_feature_importance.png)
- **Actual vs. Predicted Daily `PM2.5` (Saved v1 Hybrid):**
  ![Fig 6 — Actual vs Predicted](benchmarks/plots/fig6_actual_vs_predicted.png)
- **Attention Mechanism Ablation (`7.80 → 5.95` RMSE):**
  ![Figs 7-8 — AM Ablation](benchmarks/plots/fig7_8_am_ablation.png)
- **Deep-Learning Baselines Comparison:**
  ![Figs 9-12 — Baselines Comparison](benchmarks/plots/fig9_12_baselines_comparison.png)

Full reproducible scripts live in [benchmarks/README.md](benchmarks/README.md) and interactive Google Colab walkthroughs live in [colab/README_COLAB.md](colab/README_COLAB.md).

</details>

---

## 🧮 The Mathematics Behind Miasma

### 1. Direct Multi-Horizon Delta Forecasting (`XGBoost-Direct-Delta`)

Instead of predicting raw concentration $y_{t+h}$ recursively (which compounds errors day by day), Miasma trains **35 independent models** — one per `(pollutant p, horizon h)` for $p \in \{\text{PM2.5}, \text{PM10}, \text{NO}_2, \text{SO}_2, \text{O}_3\}$ and $h \in \{1, \dots, 7\}$ — to predict the **change (delta)** from today's live anchor $y_t$:

$$\Delta_{t,h} = y_{t+h} - y_t, \qquad \hat{y}_{t+h} = \max\!\left(0,\; y_t + \widehat{\Delta}_{t,h}(\mathbf{x}_{t,h})\right)$$

Each input vector $\mathbf{x}_{t,h} \in \mathbb{R}^{39}$ (identical in training and live serving via [`backend/services/features.py`](backend/services/features.py)) contains:
- **7 target lags:** $y_t, y_{t-1}, \dots, y_{t-6}$
- **5 momentum & volatility stats:** 3-day / 7-day rolling mean & std, plus $y_t - y_{t-1}$
- **4 co-pollutant Day-0 anchors:** current values of the other four pollutants
- **16 meteorological features:** origin weather $(T_0, RH_0, WS_0, \sin WD_0, \cos WD_0, BP_0)$, target-day forecast weather $(T_{t+h}, \dots)$, and weather deltas ($\Delta T, \Delta RH, \Delta WS, \Delta BP$)
- **7 calendar & spatial features:** cyclical target day-of-year and day-of-week encodings, month, latitude, and longitude

Cyclical encoding avoids the artificial `359° → 0°` (or `Dec 31 → Jan 1`) cliff:

$$\theta_{\sin} = \sin\!\left(\frac{2\pi \cdot d}{P}\right), \qquad \theta_{\cos} = \cos\!\left(\frac{2\pi \cdot d}{P}\right)$$

where $P = 360^\circ$ for wind direction, $365.25$ for day-of-year, and $7$ for day-of-week.

#### XGBoost Second-Order Regularized Objective

At boosting round $k$, XGBoost adds a regression tree $f_k(\mathbf{x})$ to minimize a regularized squared-error objective using a second-order Taylor expansion:

$$\mathcal{L}^{(k)} \approx \sum_{i=1}^{n}\left[ g_i f_k(\mathbf{x}_i) + \tfrac{1}{2} h_i f_k(\mathbf{x}_i)^2 \right] + \Omega(f_k), \qquad \Omega(f) = \gamma T + \tfrac{1}{2}\lambda \sum_{j=1}^{T} w_j^2 + \alpha \sum_{j=1}^{T} |w_j|$$

For squared-error loss $\ell(y_i, \hat{y}_i) = \tfrac{1}{2}(y_i - \hat{y}_i)^2$, the first and second derivatives are $g_i = \hat{y}_i^{(k-1)} - y_i$ and $h_i = 1$. With our production hyperparameters (`learning_rate=0.03`, `max_depth=4`, `min_child_weight=15`, `reg_alpha=0.5`, `reg_lambda=5.0`, `subsample=0.8`, `colsample_bytree=0.75`), the optimal leaf weight (under L2) and split gain are:

$$w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}, \qquad \mathcal{G}_{\text{split}} = \frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma$$

### 2. Evaluation Metrics & Baseline

Given $N$ test days with ground-truth values $y_i$ (mean $\bar{y}$) and predictions $\hat{y}_i$:

$$\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}, \qquad \text{MAE} = \frac{1}{N}\sum_{i=1}^{N}|y_i - \hat{y}_i|, \qquad R^2 = 1 - \frac{\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{N}(y_i - \bar{y})^2}$$

$$\text{Naive Persistence:}\quad \hat{y}^{\text{naive}}_{t+h} = y_t$$

### 3. Prototype Deep-Learning Baseline (`STL-CNN-BiLSTM-AM`)

For the benchmarked hybrid model ([`benchmarks/02_train_model.py`](benchmarks/02_train_model.py)):
- **Causal STL Decomposition** (fit strictly on `2021–2024`, `period=365`, `robust=True`):

$$Y_t = T_t + S_t + R_t$$

- **1D-CNN + BiLSTM** extracts local temporal motifs over the 7-day input sequence, then propagates hidden states forward ($\overrightarrow{\mathbf{h}}_t$) and backward ($\overleftarrow{\mathbf{h}}_t$) via input/forget/output gates:

$$\mathbf{f}_t = \sigma(\mathbf{W}_f [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f), \quad \mathbf{i}_t = \sigma(\mathbf{W}_i [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_i), \quad \mathbf{o}_t = \sigma(\mathbf{W}_o [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_o)$$

$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tanh(\mathbf{W}_c [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_c), \quad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$$

- **Additive Temporal Attention (AM)** learns which days in the 7-day window matter most:

$$e_t = \mathbf{v}^\top \tanh(\mathbf{W}_a \mathbf{h}_t + \mathbf{b}_a), \qquad \alpha_t = \frac{\exp(e_t)}{\sum_{\tau=1}^{L} \exp(e_\tau)}, \qquad \mathbf{c} = \sum_{t=1}^{L} \alpha_t \mathbf{h}_t$$

### 4. Dual AQI Sub-Index Interpolation (CPCB NAQI & 2024 US EPA)

Both Indian CPCB NAQI (supporting `PM2.5`, `PM10`, `NO₂`, `SO₂`, `O₃`, `CO`, `NH₃`) and the updated **2024 US EPA** standard compute each pollutant's sub-index $I_p$ by piecewise linear interpolation across official breakpoints $[C_{\text{lo}}, C_{\text{hi}}] \to [I_{\text{lo}}, I_{\text{hi}}]$, then report the worst pollutant:

$$I_p = \frac{I_{\text{hi}} - I_{\text{lo}}}{C_{\text{hi}} - C_{\text{lo}}}\,(C_p - C_{\text{lo}}) + I_{\text{lo}}, \qquad \text{AQI} = \max_{p}\, I_p$$

### 5. CleanPath Spatial Interpolation & Inhaled Lung Dose

To estimate exposure along every candidate route ([`backend/services/waqi.py`](backend/services/waqi.py), [`backend/services/routing.py`](backend/services/routing.py)):

- **Inverse-Distance Weighting (IDW)** over live nearby WAQI stations ($p = 2$, $\varepsilon = 0.05\text{ km}$ prevents singularity right on a pin):

$$w_k = \frac{1}{(d_k + \varepsilon)^2}, \qquad \hat{C}(x) = \frac{\sum_k w_k C_k}{\sum_k w_k}$$

- **Corridor Road-Class Micro-Exposure Factor** adjusts each segment based on OpenStreetMap road types (`+0.12` distance-weighted for expressways/flyovers/highways, `-0.08` for parks/promenades/footpaths/cycleways).
- **Estimated Inhaled `PM2.5` Mass (`µg`):**

$$\text{Dose}_{\text{PM2.5}}\;(\mu\text{g}) = \overline{C}_{\text{PM2.5}}\;(\mu\text{g/m}^3) \times \frac{T_{\min}}{60} \times V_{\text{mode}}\;(\text{m}^3/\text{hr})$$

| Mode | Ventilation Rate $V_{\text{mode}}$ | Rationale |
|---|---:|---|
| `walking` | `1.6 m³/hr` | Moderate outdoor walking respiration |
| `cycling` | `2.5 m³/hr` | Elevated exertion respiration |
| `driving` | `0.6 m³/hr` | Closed-cabin / AC partial filtration factor |

---

## 📁 Project Structure

```text
Miasa/
├── backend/
│   ├── api_server.py                 # FastAPI v2.2.0 endpoints, Day-0 fusion & lazy LRU router
│   ├── config.py                     # Zones, bounding boxes, API URLs, ventilation rates
│   ├── schemas.py                    # Pydantic response models
│   ├── requirements.txt              # Lean, TensorFlow-free runtime dependencies
│   ├── data/                         # Pre-warmed CPCB snapshot & global training CSVs
│   ├── models/                       # 35 India-12 XGBoost (delta) .joblib models + meta.json
│   ├── models_global/                # 35 Global-122 XGBoost (delta) .joblib models + meta.json
│   ├── services/                     # aqi, advisories, cpcb_datagov, features, forecasting,
│   │                                 # open_meteo (+ MET Norway), openaq, routing, waqi
│   ├── training/                     # Reproducible fetch & train_xgboost scripts
│   └── tests/                        # Pytest suite (API, AQI, advisories, forecasting, routing)
├── frontend_react/
│   ├── public/                       # manifest.webmanifest & PWA icons (192, 512, maskable, iOS)
│   ├── src/
│   │   ├── api/client.js             # API client (75s timeout for Render cold starts)
│   │   ├── components/               # HeroAirMap, AqiGaugeCard, TrendChartCard, CleanPathMap,
│   │   │                             # LiveStationMap, StationLeaderboard, PersonaGuardrails, etc.
│   │   └── utils/aqiTheme.js         # Dual-scale badges, category colors & formatters
│   ├── vercel.json                   # SPA rewrites + no-cache headers for sw.js & manifest
│   └── vite.config.js                # Vite 6 + Tailwind v4 + Workbox PWA config
├── benchmarks/                       # Reproducible Worli STL-CNN-BiLSTM-AM vs XGBoost study
│   ├── plots/                        # All comparison PNGs & CSV tables embedded above
│   ├── raw_data/ & data/             # CPCB Worli 2021-2025 CSVs & causal STL caches
│   ├── artifacts/worli/              # Saved v1 Keras hybrid bundle
│   └── README.md                     # Deep-dive benchmark report
├── colab/                            # Step-by-step Worli (92-cell) & Global GPU Colab notebooks
├── docs/assets/                      # Circular transparent README logo (miasma-logo-circle.png)
├── Dockerfile                        # Non-root python:3.11-slim runtime for 512 MB containers
├── render.yaml                       # One-click Render Free Blueprint
├── DEPLOY.md                         # Complete Render Free + Vercel deployment guide
├── Miasma_Research_Documentation.docx
└── .env.example                      # Optional API key template
```

---

## ⚡ Quick Start (5 Minutes)

### Prerequisites
- **Python 3.10+**
- **Node.js 18+**

### 1. Configure Environment Variables (Optional Keys)
Copy `.env.example` to `.env`. Without keys, Miasma still runs end-to-end using keyless **Open-Meteo**, **MET Norway**, **Photon**, and **OSRM/FOSSGIS**!

```bash
cp .env.example .env
# Optional keys for live ground-station priority tiers:
# DATA_GOV_IN_RESOURCE_ID=3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69
# DATA_GOV_IN_API_KEY=your_data_gov_in_key
# OPENAQ_API_KEY=your_openaq_key
# WAQI_API_TOKEN=your_waqi_token
```

### 2. Run the FastAPI Backend
```bash
pip install -r backend/requirements.txt
python -m uvicorn backend.api_server:app --host 0.0.0.0 --port 8000
```
Interactive Swagger docs open at **`http://localhost:8000/docs`**.

### 3. Run the React + Vite Frontend
```bash
cd frontend_react
npm install
npm run dev
```
Open **`http://localhost:5173/`**.

### 4. Run Tests & Production Build
```bash
# Backend unit & API tests
python -m pytest backend/tests -v

# Frontend production + PWA service worker build
npm --prefix frontend_react run build
```

<details>
<summary><b>🔁 Reproducing Model Training & Notebooks</b></summary>

```bash
# Re-fetch multi-city training data & retrain all 35 India-12 XGBoost (delta) models
python -m backend.training.fetch_training_data
python -m backend.training.train_xgboost

# Re-run the Worli benchmark showdown & regenerate figures
cd benchmarks
pip install -r requirements.txt xgboost
python benchmark_xgboost.py
python benchmark_fair_2x2.py
python plot_results.py
```

For zero-setup GPU exploration, see the Colab notebooks in [colab/README_COLAB.md](colab/README_COLAB.md).

</details>

---

## 📡 API Reference

| Endpoint | Purpose |
|---|---|
| `GET /` | Health check, service version (`2.2.0`), loaded India-12 & Global-122 model counts. |
| `GET /stations` | 8 Indian metro quick-select cities, 5 Mumbai zones, model metadata, and Worli `fair_2x2_showdown.csv`. |
| `GET /geocode?q={query}` | Resilient 3-tier geocoder (`Nominatim → Photon → Open-Meteo`). |
| `GET /current?latitude=&longitude=` | 4-tier Day-0 fusion + partial-station merge, dual `IN` / `US` AQI (`CO`/`NH₃` included), weather (`Open-Meteo → MET Norway`), and persona advisories. |
| `GET /forecast?latitude=&longitude=` | Live Day-0 anchor + Days `1–7` `XGBoost-Direct-Delta` predictions (dual AQI & advisories). |
| `GET /hourly?latitude=&longitude=` | Next 24-hour pollutant & dual AQI curve. |
| `GET /leaderboard?scope=india\|world\|nearby\|mumbai&sort=worst\|cleanest` | Full live station leaderboard (`CPCB India` + `WAQI World` + `Nearby` `±0.25°`). |
| `GET /cleanpath?start_lat=&start_lon=&end_lat=&end_lon=&mode=walking\|cycling\|driving` | Fastest vs. Cleanest routes, IDW pollutant sampling, road-class factor, inhaled `µg PM2.5`, departure window & `final_recommendation`. |

---

## Installing Miasma on Your Phone (PWA)

- **Android (Chrome / Edge):** Open [miasma-five.vercel.app](https://miasma-five.vercel.app) → tap the **Install App** button in the navbar (or browser menu `⋮` → **Install app**).
- **iPhone / iPad (Safari):** Open [miasma-five.vercel.app](https://miasma-five.vercel.app) → tap **Share** (`↑`) → **Add to Home Screen** → **Add**.

---

## Data Attribution & Research References

- **Primary Research Benchmark:** Sreenivasulu & Rayalu (2024), *"Enhanced PM2.5 prediction in Delhi using a novel optimized STL-CNN-BiLSTM-AM hybrid model"*, *Asian Journal of Atmospheric Environment* 18:25.
- **Official Indian Stations:** [CPCB / data.gov.in](https://data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69)
- **Global Raw Monitoring:** [OpenAQ v3](https://openaq.org/)
- **Live Station Maps & Rankings:** [WAQI / AQICN](https://aqicn.org/)
- **Atmospheric & Weather Feeds:** [Open-Meteo](https://open-meteo.com/) (CAMS) & [MET Norway](https://api.met.no/)
- **Routing & Geocoding:** [FOSSGIS Routing](https://routing.openstreetmap.de/), [OSRM](https://project-osrm.org/), [OpenStreetMap Nominatim](https://nominatim.org/) & [Photon](https://photon.komoot.io/)
- **AQI Standards:** Central Pollution Control Board (CPCB NAQI, incl. `CO` & `NH₃`) & 2024 US EPA AQI breakpoints
- **Worli Ground-Truth Benchmark:** CPCB India — Worli, Mumbai (`2021–2025`)
