"""Generate publication-quality PNG plots for Miasma's XGBoost (delta) models.

Reads:
  - ../backend/models/meta.json           (35 production models: 5 pollutants x 7 horizons)
  - ./plots/fair_2x2_showdown.csv         (apples-to-apples Worli 2x2 benchmark)

Writes to ./plots/:
  - xgb_vs_hybrid_2x2_showdown.png
  - xgb_prod_35models_rmse.png
  - xgb_prod_35models_r2.png
  - xgb_prod_heatmap_improvement.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots"
PROD_META_PATH = BASE_DIR.parent / "backend" / "models" / "meta.json"
SHOWDOWN_CSV_PATH = PLOTS_DIR / "fair_2x2_showdown.csv"

POLLUTANT_LABELS = {
    "pm2_5": "PM2.5 (µg/m³)",
    "pm10": "PM10 (µg/m³)",
    "no2": "NO2 (µg/m³)",
    "so2": "SO2 (µg/m³)",
    "o3": "O3 (µg/m³)",
}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.5,
    }
)


def plot_2x2_showdown(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    # Keep primary comparison rows (skip indented per-seed breakdown & reference row).
    keep_order = [
        ("Naive Persistence (y[t-1])", "Naive\nPersistence"),
        ("XGBoost (delta, 7x16)", "XGBoost\n(delta)"),
        ("Blend 50/50 (XGB-d + Hybrid-d)", "Blend 50/50\n(XGB + Hyb)"),
        ("STL-CNN-BiLSTM-AM (delta, 3-seed avg)", "Hybrid AM\n(delta, 3-seed)"),
        ("XGBoost (raw, 7x16)", "XGBoost\n(raw)"),
        ("STL-CNN-BiLSTM-AM (raw, 3-seed avg)", "Hybrid AM\n(raw, 3-seed)"),
    ]
    sub = df.set_index("model")
    labels, val_rmse, test_rmse, meas_rmse, test_r2, meas_r2 = [], [], [], [], [], []
    for key, short_lbl in keep_order:
        if key not in sub.index:
            continue
        row = sub.loc[key]
        labels.append(short_lbl)
        val_rmse.append(float(row["val_2024_rmse"]))
        test_rmse.append(float(row["test_all_rmse"]))
        meas_rmse.append(float(row["test_meas_rmse"]))
        test_r2.append(float(row["test_all_r2"]))
        meas_r2.append(float(row["test_meas_r2"]))

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))

    w = 0.26
    b1 = ax1.bar(x - w, val_rmse, w, color="#64748b", label="Val 2024 RMSE")
    b2 = ax1.bar(x, test_rmse, w, color="#2563eb", label="Test 2025 All (364d)")
    b3 = ax1.bar(x + w, meas_rmse, w, color="#0ea5e9", label="Test 2025 Meas (323d)")
    ax1.bar_label(b2, fmt="%.2f", padding=2, fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("RMSE (µg/m³) — lower is better")
    ax1.set_title("Fair 2×2 Showdown — RMSE", fontweight="bold")
    ax1.set_ylim(0, max(val_rmse + test_rmse + meas_rmse) * 1.18)
    ax1.legend(fontsize=8)

    w2 = 0.34
    r1 = ax2.bar(x - w2 / 2, test_r2, w2, color="#16a34a", label="Test 2025 All (364d)")
    r2 = ax2.bar(x + w2 / 2, meas_r2, w2, color="#86efac", label="Test 2025 Meas (323d)")
    ax2.bar_label(r1, fmt="%.3f", padding=2, fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel("R² Score — higher is better")
    ax2.set_title("Fair 2×2 Showdown — R²", fontweight="bold")
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=8)

    fig.suptitle(
        "Worli CPCB Benchmark — XGBoost vs. STL-CNN-BiLSTM-AM vs. Naive (Zero 2025 Peeking)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = PLOTS_DIR / "xgb_vs_hybrid_2x2_showdown.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def plot_prod_curves(meta: dict, metric_key: str, ylabel: str, title: str, out_name: str) -> None:
    pollutants = meta["pollutants"]
    horizons = meta["horizons"]
    x_labels = [f"t+{h}" for h in horizons]

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.6))
    axes_flat = axes.ravel()

    for idx, pol in enumerate(pollutants):
        ax = axes_flat[idx]
        xgb_vals = [float(meta["models"][pol][str(h)]["metrics"][metric_key]) for h in horizons]
        naive_vals = [float(meta["models"][pol][str(h)]["naive_persistence"][metric_key]) for h in horizons]

        ax.plot(horizons, xgb_vals, marker="o", linewidth=2.2, color="#2563eb", label="XGBoost (delta)")
        ax.plot(
            horizons,
            naive_vals,
            marker="s",
            linestyle="--",
            linewidth=1.8,
            color="#dc2626",
            label="Naive Persistence",
        )
        ax.fill_between(
            horizons,
            xgb_vals,
            naive_vals,
            color="#2563eb",
            alpha=0.08,
        )
        ax.set_xticks(horizons)
        ax.set_xticklabels(x_labels)
        ax.set_title(POLLUTANT_LABELS.get(pol, pol.upper()), fontweight="bold")
        ax.set_ylabel(ylabel)
        if metric_key == "r2":
            lo = min(0.0, min(xgb_vals + naive_vals) - 0.05)
            ax.set_ylim(lo, 1.02)
        ax.legend(fontsize=8)

    # Summary panel in slot 6.
    ax_info = axes_flat[5]
    ax_info.axis("off")
    dr = meta["date_range"]
    summary_text = (
        f"Production Model Summary\n"
        f"────────────────────────\n"
        f"Architecture : {meta['architecture']}\n"
        f"Source       : Open-Meteo (CAMS)\n"
        f"Zones        : {', '.join(z.upper() for z in meta['zones'])}\n"
        f"Train Start  : {dr['start']}\n"
        f"Val Start    : {dr['val_start']}\n"
        f"Test Start   : {dr['test_start']}\n"
        f"Test End     : {dr['end']}\n"
        f"Wins vs Naive: {meta['wins_vs_naive']}\n"
        f"Trained UTC  : {meta['trained_at_utc'][:19]}Z"
    )
    ax_info.text(
        0.05,
        0.5,
        summary_text,
        va="center",
        ha="left",
        fontsize=9.5,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = PLOTS_DIR / out_name
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def plot_improvement_heatmap(meta: dict) -> None:
    pollutants = meta["pollutants"]
    horizons = meta["horizons"]
    matrix = np.zeros((len(pollutants), len(horizons)), dtype=np.float64)

    for i, pol in enumerate(pollutants):
        for j, h in enumerate(horizons):
            xgb_rmse = float(meta["models"][pol][str(h)]["metrics"]["rmse"])
            naive_rmse = float(meta["models"][pol][str(h)]["naive_persistence"]["rmse"])
            matrix[i, j] = (naive_rmse - xgb_rmse) / naive_rmse * 100.0

    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    im = ax.imshow(matrix, cmap="YlGn", aspect="auto", vmin=0, vmax=max(35.0, float(matrix.max())))

    ax.set_xticks(np.arange(len(horizons)))
    ax.set_xticklabels([f"t+{h}" for h in horizons], fontweight="bold")
    ax.set_yticks(np.arange(len(pollutants)))
    ax.set_yticklabels([p.upper() for p in pollutants], fontweight="bold")

    for i in range(len(pollutants)):
        for j in range(len(horizons)):
            val = matrix[i, j]
            txt_color = "white" if val > (matrix.max() * 0.62) else "#0f172a"
            ax.text(j, i, f"-{val:.1f}%", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("RMSE Reduction vs. Naive (%)")
    ax.grid(False)
    ax.set_title(
        "Production XGBoost (delta) — RMSE Reduction vs. Naive Persistence (35/35 Wins)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    out = PLOTS_DIR / "xgb_prod_heatmap_improvement.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    if SHOWDOWN_CSV_PATH.is_file():
        plot_2x2_showdown(SHOWDOWN_CSV_PATH)
    else:
        print(f"Skipping 2x2 showdown plot (missing {SHOWDOWN_CSV_PATH})")

    if not PROD_META_PATH.is_file():
        raise FileNotFoundError(f"Production meta.json not found: {PROD_META_PATH}")
    meta = json.loads(PROD_META_PATH.read_text(encoding="utf-8"))

    plot_prod_curves(
        meta,
        metric_key="rmse",
        ylabel="RMSE (µg/m³) — lower is better",
        title="Production 35 XGBoost (delta) Models vs. Naive — RMSE Across t+1 to t+7",
        out_name="xgb_prod_35models_rmse.png",
    )
    plot_prod_curves(
        meta,
        metric_key="r2",
        ylabel="R² Score — higher is better",
        title="Production 35 XGBoost (delta) Models vs. Naive — R² Across t+1 to t+7",
        out_name="xgb_prod_35models_r2.png",
    )
    plot_improvement_heatmap(meta)
    print(f"\nAll XGBoost plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
