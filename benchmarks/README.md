# Benchmarks — Hybrid (`STL-CNN-BiLSTM-AM`) vs. `XGBoost`

This folder preserves the complete offline modeling study that drove the architecture decision for **Miasma** (`backend/` + `frontend_react/`). It was moved here from the original `mumbai_pm25/` prototype folder so that:

1. **The live production backend stays lean and TensorFlow-free** (`xgboost` + `scikit-learn` + `joblib` + `fastapi`), making installation, local demos, and free-tier hosting fast and reliable.
2. **All research artifacts remain reproducible and self-contained** — every script resolves paths via `BASE_DIR = Path(__file__).resolve().parent`, so moving the folder into `benchmarks/` keeps every script runnable as-is.
3. **Engineering decisions are backed by evidence** — anyone reviewing this project (mentors, recruiters, or collaborators) can inspect the exact data, scripts, metrics, and figures explaining *why* `XGBoost (delta)` was chosen over the paper's `STL-CNN-BiLSTM-AM` hybrid for production.

---

## Why We Ran This Comparison

Our initial prototype reproduced the **`STL-CNN-BiLSTM-AM`** architecture from:

> Sreenivasulu & Rayalu (2024), *"Enhanced PM2.5 prediction in Delhi using a novel optimized STL-CNN-BiLSTM-AM hybrid model"*, *Asian Journal of Atmospheric Environment* 18:25.

When reviewing that paper carefully alongside the Miasma README requirements, two critical gaps stood out:

1. **The paper never benchmarked against `XGBoost` or `Naive Persistence`.** It mentioned XGBoost only once in its literature review (p. 2) and compared solely against four deep-learning baselines (`CNN-BiLSTM`, `BiLSTM`, `LSTM`, `CNN`).
2. **The paper reported `R² = 0.997–0.998` (`RMSE = 2.93–4.61 µg/m³`) on high-variance Delhi daily `PM2.5`**, with `trend` dominating permutation importance (Fig. 5) — whereas our strictly causal, leak-free Worli implementation gave `R² = 0.698` (`RMSE = 5.95 µg/m³`). That motivated a head-to-head, strictly leak-free test comparing **raw vs. delta targets**, **`XGBoost` vs. `STL-CNN-BiLSTM-AM`**, and **`Naive Persistence`** on the exact same Mumbai Worli dataset.

---

## What Is Inside `benchmarks/`

| Path | Purpose |
|---|---|
| `raw_data/` | Manually downloaded CPCB 24-hour daily exports for **Worli, Mumbai - MPCB** (`worli_2021.csv` – `worli_2025.csv`). Note: no `O3` column, blank end-of-year rows, and stuck 2025 readings (`NH3 ≈ 20.9`, `NOx ≈ 0`). |
| `data/` | Cleaned continuous daily CSV (`worli_daily_clean.csv`) and leak-free causal STL caches (`*_stl_*_cache.csv`). |
| `01_merge_and_clean.py` | Strips CPCB metadata headers, normalizes columns, reindexes continuous daily dates, drops columns `>80%` missing, linearly interpolates remaining gaps. |
| `02_train_model.py` | Paper-aligned `STL-CNN-BiLSTM-AM` training pipeline with causal STL decomposition, lag features (`PM2.5_lag1..7`), Pearson `|r| > 0.2` selection, and `BayesianOptimization` (`keras-tuner`). |
| `restore_v1.py` | Restores the champion `v1_trial_06` checkpoint into `artifacts/worli/` and recomputes all-day + measured-only metrics. |
| `main.py` | Original single-target, 1-day-ahead FastAPI prototype (`POST /predict` with manual 7-day feature matrix). |
| `test_predict.py` | Live CLI smoke test for the original `main.py` prototype. |
| `plot_results.py` | Generates Figs. 2, 5, 6, 7–8 (attention ablation), and 9–12 (deep-learning baseline comparison) plus `metrics_summary.csv`. |
| `benchmark_xgboost.py` | First leak-free `XGBoost` benchmark (raw vs. delta, 16-feat vs. `7×16` flat window vs. 69 rich features) + direct 7-day multi-horizon check. |
| `benchmark_fair_2x2.py` | **Final apples-to-apples `2×2` showdown:** `2021–2023` train → `2024` internal validation/early stopping → refit `2021–2024` → evaluate once on untouched `2025` (zero test-set peeking for *any* model). |
| `artifacts/worli/` | Saved `v1` Keras hybrid bundle (`model.keras`, `x_scaler.joblib`, `y_scaler.joblib`, `meta.json`). |
| `.tuner_cache/` | KerasTuner search history for Worli `PM2.5` (and exploratory `PM10` run). |
| `plots/` | All PNG figures and CSV result tables showcased below. |

---

## Key Findings & Results

### 1. Data Discovery: Worli 2025 Distribution Shift

Before comparing models, inspecting the cleaned Worli `PM2.5` distribution revealed a major regime shift between training and test years:

| Split | Days | Mean (`µg/m³`) | Std (`µg/m³`) | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| Train (`2021–2024`) | 1,461 | 38.75 | **29.10** | 3.07 | 29.13 | 191.50 |
| Test (`2025`) | 364 | 43.19 | **10.84** | 26.99 | 38.71 | 90.15 |

Because `2025` had nearly **3× lower variance** and a higher floor (`27` vs. `3 µg/m³`), **raw-target** models trained on `2021–2024` pulled predictions toward historical seasonal extremes. Switching to a **delta target** ($\Delta_t = y_t - y_{t-1}$, anchored on yesterday's actual reading) solved this immediately for **both** architectures.

---

### 2. Fair `2×2` Showdown (`fair_2x2_showdown.csv`)

Protocol: **`2021–2023` train (`1,081` days) → `2024` internal val (`366` days) → refit `2021–2024` (`1,447` days) → evaluate once on untouched `2025` (`364` days all / `323` measured-only)**. Identical `7×16` past input window for every model.

| Model | `val_2024` RMSE | `test_2025` All RMSE | `test_2025` MAE | `test_2025` R² | `test_2025` Meas (323d) RMSE | `test_2025` Meas R² | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| **Naive Persistence (`y[t-1]`)** | 8.6733 | **4.0773** | **2.0084** | **0.8581** | **4.3253** | **0.8157** | Baseline |
| **XGBoost (delta, `7×16`)** | **8.3506** | **4.2120** | **2.5420** | **0.8486** | **4.4438** | **0.8055** | `n_trees=118` |
| **STL-CNN-BiLSTM-AM (delta, 3-seed avg)** | 8.3560 | 4.8401 | 3.3094 | 0.8000 | 5.0266 | 0.7511 | `epochs=[51, 58, 53]` |
| &nbsp;&nbsp;`└─ seed 42 / 7 / 123` | — | `4.6053 / 4.9892 / 5.2833` | — | — | `4.8004 / 5.2002 / 5.3620` | — | High seed spread (`0.68`) |
| **Blend 50/50 (`XGB-d + Hybrid-d`)** | **8.2793** | 4.3085 | 2.6956 | 0.8416 | 4.5224 | 0.7986 | Fixed 0.5 / 0.5 |
| **Blend Val-Tuned (`0.51 XGB-d / 0.49 Hyb-d`)** | **8.2793** | 4.3020 | 2.6869 | 0.8420 | 4.5164 | 0.7991 | Weight fit on 2024 |
| **XGBoost (raw, `7×16`)** | 13.4817 | 6.7863 | 4.9017 | 0.6069 | 7.0380 | 0.5121 | `n_trees=79` |
| **STL-CNN-BiLSTM-AM (raw, 3-seed avg)** | 11.7330 | 8.3448 | 6.5043 | 0.4056 | 8.5057 | 0.2874 | `epochs=[3, 4, 9]` |
| *`[ref]` Saved v1 Hybrid (raw, 2025-ES)* | — | *5.9452* | *4.2941* | *0.6983* | *6.1985* | *0.6216* | Early-stopped on 2025 |

**What this proved:**
- **Early stopping on `2025` had inflated `v1` by `+2.40 µg/m³` RMSE** (`5.95` vs. `8.34` once `2025` peeking was removed).
- **Delta-target forecasting slashed error by ~38–42%** on both `XGBoost` (`6.79 → 4.21`) and `STL-CNN-BiLSTM-AM` (`8.34 → 4.84`).
- **On a normal year (`2024`), both delta models beat Naive Persistence** (`8.35` vs. `8.67`), and the **50/50 blend won overall (`8.28`)**, showing complementary signals.
- **Under `2025` distribution shift, `XGBoost (delta)` beat `STL-CNN-BiLSTM-AM (delta)` by `0.63 µg/m³`** (`4.21` vs. `4.84`) with **zero random-seed fragility**.

---

### 3. Original Deep-Learning Baseline & Ablation Table (`metrics_summary.csv`)

Saved `v1` Worli `2025` results comparing `STL-CNN-BiLSTM-AM` against the paper's four deep-learning baselines (all raw-target):

| Model | RMSE (`µg/m³`) | MAE (`µg/m³`) | R² |
|---|---:|---:|---:|
| Naive (Persistence) | **4.0773** | **2.0084** | **0.8581** |
| STL-CNN-BiLSTM-AM (saved v1) | 5.9452 | 4.2941 | 0.6983 |
| BiLSTM | 6.9765 | 5.0250 | 0.5846 |
| LSTM | 7.1095 | 5.3872 | 0.5686 |
| CNN-BiLSTM | 7.7455 | 5.7624 | 0.4879 |
| STL-CNN-BiLSTM (no AM) | 7.7954 | 5.4099 | 0.4813 |
| CNN | 9.1595 | 6.9388 | 0.2839 |

---

### 4. Multi-Horizon 7-Day Preview (`xgboost_multihorizon_7day.csv`)

Testing direct multi-horizon `XGBoost (delta)` (69 rich features) on Worli `2025`:

| Horizon | Trees | XGB RMSE | XGB MAE | XGB R² | Naive RMSE | Naive R² | Beats Naive? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `t+1` | 327 | 5.6298 | 3.7793 | 0.7295 | 4.0773 | 0.8581 | No |
| `t+2` | 202 | 6.4622 | 4.2544 | 0.6394 | 5.4977 | 0.7390 | No |
| `t+3` | 212 | 6.9710 | 4.3160 | 0.5754 | 6.5144 | 0.6292 | No |
| `t+4` | 234 | 7.6629 | 4.4443 | 0.4809 | 7.4574 | 0.5083 | No |
| `t+5` | 226 | 8.2415 | 4.7238 | 0.3922 | 8.0725 | 0.4169 | No |
| `t+6` | 86 | **8.4518** | 4.8282 | **0.3530** | 8.6481 | 0.3226 | **Yes** |
| `t+7` | 56 | **8.6930** | 4.8830 | **0.3070** | 9.2986 | 0.2071 | **Yes** |

*(In the production `backend/`, we refine this further with a compact feature set plus **Open-Meteo's future 7-day weather forecasts** `AT, RH, WS, WD, BP` pooled across 5 Mumbai zones.)*

---

## Why We Chose `XGBoost (delta)` for Production

| Decision Factor | `XGBoost (delta)` | `STL-CNN-BiLSTM-AM` |
|---|---|---|
| **Performance on `~1.4k`-row daily data** | Winner on untouched `2025` (`4.21` vs. `4.84`); tied on `2024` (`8.35`) | High variance (`0.68 µg/m³` swing across seeds) |
| **Scaling to `5 pollutants × 7 horizons`** | Trains all 35 models in seconds on CPU | Hours of tuning per station & pollutant |
| **Missing sensor data** | Native sparsity-aware `NaN` branching | Requires full interpolation + scaling |
| **Serving footprint & speed** | Tiny `.joblib` files, `<1 ms` inference, **no TensorFlow** | Heavy TF/Keras runtime & slow cold start |
| **Explainability** | Built-in feature importance & SHAP | Requires permutation sweeps |
| **Future upgrade path** | Drop-in ensemble with neural models if hourly data is added later | Shines more on large hourly datasets (`35k+` rows/station) |

---

## Plot Showcase (Worli `STL-CNN-BiLSTM-AM` Study)

### Fig. 2 — Causal STL Decomposition (Training Split: 2021–2024)
Separating daily `PM2.5` into long-term trend, recurring annual seasonality, and short-term residuals without leaking `2025`.

![Fig. 2 — STL Decomposition of Daily PM2.5](plots/fig2_stl_decomposition.png)

### Fig. 5 — Permutation Feature Importance (ΔRMSE on 2025 Test Set)
Measures how much test RMSE worsens when each feature is shuffled — highlighting dominant drivers like `PM2.5_lag1`, `PM10`, and seasonal structure.

![Fig. 5 — Permutation Feature Importance Radar](plots/fig5_feature_importance.png)

### Fig. 6 — Actual vs. Predicted Daily `PM2.5` (2025 Test Year)
Saved `v1` `STL-CNN-BiLSTM-AM` predictions overlaid against measured Worli `PM2.5` throughout `2025`.

![Fig. 6 — Actual vs. Predicted Daily PM2.5](plots/fig6_actual_vs_predicted.png)

### Figs. 7–8 — Attention Mechanism (AM) Ablation
Adding additive temporal attention dropped RMSE from `7.80` to `5.95 µg/m³` and raised `R²` from `0.481` to `0.698` vs. `STL-CNN-BiLSTM` without AM.

![Figs. 7–8 — Attention Mechanism Ablation](plots/fig7_8_am_ablation.png)

### Figs. 9–12 — Comparison Against Deep-Learning Baselines
`STL-CNN-BiLSTM-AM` outperformed `CNN-BiLSTM`, `BiLSTM`, `LSTM`, and `CNN` on raw daily Worli data (before our follow-up benchmark showed `XGBoost (delta)` beats all of them on untouched `2025`).

![Figs. 9–12 — Deep-Learning Baselines Comparison](plots/fig9_12_baselines_comparison.png)

---

## How to Re-Run the Benchmarks

From the `benchmarks/` directory:

```bash
# Requires TensorFlow/Keras (excluded from production backend/requirements.txt)
pip install -r requirements.txt xgboost

python 01_merge_and_clean.py --station worli
python benchmark_xgboost.py
python benchmark_fair_2x2.py
python plot_results.py
```

*(Note: `02_train_model.py` runs full KerasTuner Bayesian Optimization and is slow on CPU.)*
