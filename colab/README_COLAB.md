# Worli CPCB (2021–2025) Google Colab Guide

Run the entire Worli `PM2.5` pipeline live in Google Colab — **one small cell at a time (`Shift + Enter`)** — structured in the exact step-by-step EDA & Data Cleansing classroom flow (`EDA.ipynb` / `Data_Cleansing.ipynb` style: single focused action per cell + short `#` observation cells after outputs).

## 1. Upload Folder to Google Drive (~670 KB total)

Create this folder structure inside your Google Drive:

```text
MyDrive/
└── Miasa_Worli_Colab/
    ├── raw_data/
    │   ├── worli_2021.csv      # copy from benchmarks/raw_data/
    │   ├── worli_2022.csv
    │   ├── worli_2023.csv
    │   ├── worli_2024.csv
    │   └── worli_2025.csv
    └── artifacts_v1/           # optional (to compare against saved Keras hybrid)
        ├── model.keras         # copy from benchmarks/artifacts/worli/
        ├── x_scaler.joblib
        ├── y_scaler.joblib
        └── meta.json
```

## 2. Open the Notebook in Google Colab

1. Go to [colab.research.google.com](https://colab.research.google.com).
2. Click **File → Upload notebook** and select `colab/miasma_worli_colab_walkthrough.ipynb`.
3. Runtime: default **CPU** executes all **92 cells (15 markdown, 77 code)** in ~30–45 seconds (`RUN_HYBRID_DELTA_TRAINING = False`).
   - *(Optional)* To watch `STL-CNN-BiLSTM-AM (delta)` train live, switch to **Runtime → Change runtime type → T4 GPU** and set `RUN_HYBRID_DELTA_TRAINING = True` in the config cell.

## 3. Presenter Pacing Guide (14 Sections, 92 Cells)

Press **`Shift + Enter`** cell by cell and read the short `#` observation cells between steps:

1. **Libraries & Connect to Google Drive** — imports (`pandas`, `seaborn`, `scipy`, `xgboost`, `statsmodels`), config toggles, `drive.mount`, folder check, `worli_*.csv` sizes.
2. **Inspect & Load Raw CPCB CSV Exports** — 10-line metadata preamble, auto header detection (`header_row = 10`), per-year audit (`has_O3 = False`), merge into `raw_df`, `head(4)`, `shape`.
3. **Handling Inappropriate Data** — `info()`, column data-type classification, datetime/numeric parsing (`NaT` check), `describe()`, Mean-vs-Median notes, duplicate rows/columns checks, negative/physical-bounds checks, `2025` `NOx`/`NH3` sensor audit, continuous daily calendar reindexing (`1,825` rows).
4. **Data Pre-processing (Missing Values)** — `NaN`/`None`/`NaT` concept intro, `isna().sum()`, missingness chart (`2,806` missing cells, `BP 34.7%`), side-by-side imputation comparison (`dropna` vs `mean` vs `ffill` vs `bfill` vs `linear`), `>80%` rule, linear interpolation (`0` NaNs), `measured_mask_2025` (`323` real days), save `worli_daily_clean.csv`.
5. **Analyse Distribution** — yearly summary table (`2025` **`2.68×` std drop**), timeline plot, `PM2.5` histplot/KDE, `2021–2024` vs `2025` shift overlay, co-pollutant histograms, skewness table, yearly boxplots.
6. **Outlier Detection (IQR Method)** — reusable `outlierDetection()` function, per-column fence table, boxplots, and domain-aware note explaining **why we keep real winter pollution spikes**.
7. **Analyse Correlations** — sorted correlation bar chart with `PM2.5`, 15×15 `sns.heatmap`, `PM10 vs PM2.5` and `RH vs PM2.5` scatter plots colored by year.
8. **Scaling & Normalization (Concept Check)** — visual `Original` vs `MinMaxScaler [0, 1]` vs `Box-Cox` check on `PM2.5` (explaining why XGBoost needs no scaling while neural nets do).
9. **Leak-Free Causal STL Decomposition** — `STL(period=365, robust=True)` fit strictly on `2021–2024`, projected flat onto `2025`, with boundary table check.
10. **Lag Features, Pearson Selection & Chronological Split** — `PM2.5_lag1..7`, train-only `|r| > 0.2` selection (`16` kept / `8` dropped), `(7×16)` 3D & `(112,)` flat windows, strict `2021–2023 / 2024 / 2025` split.
11. **Model Development — Progressive Comparison** — `Naive Persistence (4.08)` → `XGBoost RAW (6.79)` → **`XGBoost DELTA (4.21, ~38% drop vs RAW)`** → optional `STL-CNN-BiLSTM-AM` comparison + summary CSV.
12. **Evaluation Dashboard & 7-Day Multi-Horizon Forecast** — 4-panel dashboard + direct `t+1..t+7` loop (**5/7 wins** on `t+3..t+7`) + plot.
13. **Explainability — Split Gain & Exact TreeSHAP** — global Top-12 split gain + interactive `TARGET_DATE = "2025-11-15"` 7-day window, anchor equation, and TreeSHAP waterfall.
14. **Save Model & Outputs Back to Google Drive** — writes `xgb_worli_delta.joblib`, `meta.json`, CSVs, and PNGs into `MyDrive/Miasa_Worli_Colab/outputs/`, plus reload-and-predict `predict_next_day()` check.

## Regenerating the Notebooks

If you edit `colab/build_notebook.py` or `colab/build_global_comparison_notebook.py`:
```bash
python colab/build_notebook.py
python colab/build_global_comparison_notebook.py
```

---

# Global `10.2×` Showdown: `XGBoost (delta)` vs. `STL-CNN-BiLSTM-AM`

To benchmark both architectures on the exact **195,078-row / 122-zone** global dataset (`backend/data/global_daily_openmeteo.csv`, `25.8 MB`):

1. **Upload notebook:** Open [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → `colab/miasma_global_hybrid_vs_xgb.ipynb`.
2. **Switch to GPU:** **Runtime → Change runtime type → T4 GPU**.
3. **Provide the dataset:** Create any folder in Google Drive (e.g. `MyDrive/Miasa_Global_Colab/` or `MyDrive/Miasa/`) and copy `backend/data/global_daily_openmeteo.csv` inside it — the notebook mounts Drive and automatically searches `MyDrive` (up to 4 folders deep) to locate the CSV and save outputs into an `outputs/` subfolder right beside it.
4. **Run all cells:** Evaluates **Naive Persistence**, **Global `XGBoost (delta)` (`t+1..t+7`)**, **`STL-CNN-BiLSTM-AM (Past-Only)`**, **`STL-CNN-BiLSTM-AM (Weather-Fused, 3 seeds)`**, and a **Val-Tuned Ensemble Blend** on the untouched `>= 2026-06-24` holdout (`21,960` samples/horizon globally + `2,160` India-12 subset), saving tables and plots to `MyDrive/Miasa_Global_Colab/outputs/`.
5. **Equivalent standalone CLI script:** `python benchmarks/benchmark_global_hybrid_vs_xgb.py` (supports `--quick` for a fast 18-zone smoke run).
