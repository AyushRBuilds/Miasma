"""Optional helper to normalize manually downloaded CPCB daily CSV/XLSX exports.

Reuses the cleaning conventions established in `benchmarks/01_merge_and_clean.py`
so extra CPCB stations can be ingested later for ground-truth validation or
bias-calibration studies against Open-Meteo without modifying the live backend.

Usage:
    python -m backend.training.ingest_cpcb_csv --station bandra --raw-dir benchmarks/raw_data
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from backend.config import DATA_DIR

MISSING_TOKENS = {"", "none", "na", "n/a", "nan", "null", "-", "--", "..."}
COLUMN_ALIASES = {
    "date from": "date",
    "from date": "date",
    "date": "date",
    "pm2.5": "pm2_5",
    "pm25": "pm2_5",
    "pm10": "pm10",
    "no2": "no2",
    "so2": "so2",
    "ozone": "o3",
    "o3": "o3",
    "rh": "rh",
    "ws": "ws",
    "wd": "wd",
    "bp": "bp",
    "at": "at",
}


def _norm(val: object) -> str:
    txt = re.sub(r"\s*\([^)]*\)\s*", "", str(val).strip())
    return re.sub(r"\s+", " ", txt).strip().lower()


def ingest_station(station: str, raw_dir: Path, out_dir: Path) -> Path:
    candidates = sorted(
        p for p in raw_dir.glob(f"{station}_*") if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls"}
    )
    if not candidates:
        raise FileNotFoundError(f"No files matching '{station}_*' found in {raw_dir}")

    frames: list[pd.DataFrame] = []
    for path in candidates:
        preview = (
            pd.read_csv(path, header=None, nrows=30, dtype=str, keep_default_na=False)
            if path.suffix.lower() == ".csv"
            else pd.read_excel(path, header=None, nrows=30, dtype=str).fillna("")
        )
        header_row = 0
        for idx, row in preview.iterrows():
            if {"from date", "date from"} & {_norm(c) for c in row.tolist()}:
                header_row = int(idx)
                break
        df = (
            pd.read_csv(path, header=header_row, dtype=str, keep_default_na=False)
            if path.suffix.lower() == ".csv"
            else pd.read_excel(path, header=header_row, dtype=str).fillna("")
        )
        rename = {c: COLUMN_ALIASES[_norm(c)] for c in df.columns if _norm(c) in COLUMN_ALIASES}
        df = df.rename(columns=rename)
        keep = [c for c in ["date", "pm2_5", "pm10", "no2", "so2", "o3", "at", "rh", "ws", "wd", "bp"] if c in df.columns]
        frames.append(df[keep].copy())

    merged = pd.concat(frames, ignore_index=True)
    merged["date"] = pd.to_datetime(merged["date"], dayfirst=True, errors="coerce").dt.normalize()
    merged = merged.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="first")
    for col in merged.columns:
        if col == "date":
            continue
        s = merged[col].astype(str).str.strip()
        s = s.mask(s.str.lower().isin(MISSING_TOKENS), np.nan)
        merged[col] = pd.to_numeric(s, errors="coerce")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"cpcb_{station}_validation.csv"
    merged["date"] = merged["date"].dt.strftime("%Y-%m-%d")
    merged.to_csv(out_path, index=False)
    print(f"Saved normalized CPCB validation file ({len(merged)} rows) -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize manual CPCB CSV/XLSX files for validation.")
    parser.add_argument("--station", required=True)
    parser.add_argument("--raw-dir", default="benchmarks/raw_data")
    parser.add_argument("--out-dir", default=str(DATA_DIR))
    args = parser.parse_args()
    ingest_station(args.station.strip().lower(), Path(args.raw_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
