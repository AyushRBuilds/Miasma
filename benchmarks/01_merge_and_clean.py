"""Merge and clean yearly CPCB daily (24H) exports for a Mumbai station.

Reads all `raw_data/<station>_*` files (.csv or .xlsx), strips CPCB metadata
headers, normalizes column names, parses DD-MM-YYYY dates, reindexes to a
continuous daily grid, drops columns with >80% missing values, linearly
interpolates remaining gaps, and writes `data/<station>_daily_clean.csv`.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_data"
DATA_DIR = BASE_DIR / "data"

MISSING_TOKENS = {"", "none", "na", "n/a", "nan", "null", "-", "--", "..."}
MISSING_DROP_THRESHOLD = 0.80  # Drop columns with >80% missing values

# Canonical column order expected by downstream training.
CANONICAL_FEATURES = [
    "PM2.5",
    "PM10",
    "NO",
    "NO2",
    "NH3",
    "SO2",
    "NOx",
    "CO",
    "Benzene",
    "RH",
    "WS",
    "WD",
    "SR",
    "BP",
    "AT",
]

# Normalized lookup mapping (lowercased, stripped of unit suffixes and symbols).
COLUMN_ALIASES: dict[str, str] = {
    "date from": "date",
    "from date": "date",
    "date": "date",
    "date to": "__drop__",
    "to date": "__drop__",
    "pm2.5": "PM2.5",
    "pm25": "PM2.5",
    "pm10": "PM10",
    "no": "NO",
    "no2": "NO2",
    "nh3": "NH3",
    "so2": "SO2",
    "nox": "NOx",
    "co": "CO",
    "benzene": "Benzene",
    "rh": "RH",
    "ws": "WS",
    "wd": "WD",
    "sr": "SR",
    "bp": "BP",
    "at": "AT",
}


def _normalize_header(raw_name: object) -> str:
    """Strip unit suffixes like '(µg/m³)' and normalize whitespace/casing."""
    text = str(raw_name).strip()
    text = re.sub(r"\s*\([^)]*\)\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def _detect_header_row(file_path: Path, max_scan_rows: int = 30) -> int:
    """Find the 0-based row index containing 'From Date' or 'Date From'."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        preview = pd.read_csv(
            file_path, header=None, nrows=max_scan_rows, dtype=str, keep_default_na=False
        )
    elif suffix in {".xlsx", ".xls"}:
        preview = pd.read_excel(
            file_path, header=None, nrows=max_scan_rows, dtype=str
        ).fillna("")
    else:
        raise ValueError(f"Unsupported file format: {file_path.name}")

    for idx, row in preview.iterrows():
        normalized = {_normalize_header(cell) for cell in row.tolist()}
        if "from date" in normalized or "date from" in normalized:
            return int(idx)

    # Fallback: first row if no explicit CPCB metadata block is present.
    return 0


def _read_raw_file(file_path: Path) -> pd.DataFrame:
    """Read a single CPCB .csv or .xlsx export starting at its header row."""
    header_row = _detect_header_row(file_path)
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(file_path, header=header_row, dtype=str, keep_default_na=False)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path, header=header_row, dtype=str).fillna("")
    else:
        raise ValueError(f"Unsupported file format: {file_path.name}")

    # Drop completely empty spacer columns produced by Excel exports.
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]

    rename_map: dict[str, str] = {}
    drop_cols: list[str] = []
    for col in df.columns:
        key = _normalize_header(col)
        target = COLUMN_ALIASES.get(key)
        if target == "__drop__":
            drop_cols.append(col)
        elif target is not None:
            rename_map[col] = target

    if drop_cols:
        df = df.drop(columns=drop_cols)
    df = df.rename(columns=rename_map)

    if "date" not in df.columns:
        raise ValueError(
            f"Could not find 'From Date' / 'Date From' column in {file_path.name}. "
            f"Detected columns: {list(df.columns)}"
        )

    keep_cols = ["date"] + [c for c in CANONICAL_FEATURES if c in df.columns]
    df = df[keep_cols].copy()
    return df


def _clean_string_placeholders(series: pd.Series) -> pd.Series:
    """Replace CPCB placeholder strings with NaN."""
    cleaned = series.astype(str).str.strip()
    mask = cleaned.str.lower().isin(MISSING_TOKENS)
    return cleaned.mask(mask, np.nan)


def merge_and_clean(station: str = "worli") -> Path:
    """Merge, clean, and save daily data for the specified station."""
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw data directory not found: {RAW_DIR}")

    candidates = sorted(
        p
        for p in RAW_DIR.glob(f"{station}_*")
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls"}
    )
    if not candidates:
        raise FileNotFoundError(
            f"No raw files matching '{station}_*' (.csv/.xlsx) found in {RAW_DIR}"
        )

    print(f"Found {len(candidates)} raw file(s) for station '{station}':")
    frames: list[pd.DataFrame] = []
    for path in candidates:
        df = _read_raw_file(path)
        print(f"  - {path.name}: {len(df)} rows, {len(df.columns) - 1} feature columns")
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)

    # Parse dates (CPCB exports use DD-MM-YYYY HH:MM) and drop unparseable rows.
    merged["date"] = _clean_string_placeholders(merged["date"])
    merged["date"] = pd.to_datetime(merged["date"], dayfirst=True, errors="coerce")
    invalid_dates = int(merged["date"].isna().sum())
    if invalid_dates:
        print(f"Dropping {invalid_dates} row(s) with unparseable dates.")
        merged = merged.dropna(subset=["date"])

    # Normalize to date-only midnight timestamps for strict daily alignment.
    merged["date"] = merged["date"].dt.normalize()

    feature_cols = [c for c in CANONICAL_FEATURES if c in merged.columns]
    for col in feature_cols:
        merged[col] = pd.to_numeric(_clean_string_placeholders(merged[col]), errors="coerce")

    # Deduplicate dates: keep the row with the most non-null measurements.
    dup_count = int(merged.duplicated(subset=["date"]).sum())
    if dup_count:
        print(f"Removing {dup_count} duplicate date row(s) (keeping most complete record).")
        merged["_non_null"] = merged[feature_cols].notna().sum(axis=1)
        merged = (
            merged.sort_values(["date", "_non_null"], ascending=[True, False])
            .drop_duplicates(subset=["date"], keep="first")
            .drop(columns=["_non_null"])
        )

    merged = merged.sort_values("date").reset_index(drop=True)

    # Reindex to a continuous daily calendar grid (fills missing days like Dec 31).
    full_range = pd.date_range(start=merged["date"].min(), end=merged["date"].max(), freq="D")
    missing_calendar_days = len(full_range) - len(merged)
    merged = merged.set_index("date").reindex(full_range)
    merged.index.name = "date"
    if missing_calendar_days:
        print(
            f"Reindexed to continuous daily range "
            f"({full_range.min().date()} to {full_range.max().date()}): "
            f"inserted {missing_calendar_days} missing calendar day(s) as NaN."
        )

    # Report missingness and drop columns with >80% missing values.
    print("\nMissing value summary (before dropping / interpolation):")
    dropped_cols: list[str] = []
    for col in feature_cols:
        missing_frac = float(merged[col].isna().mean())
        status = "DROP (>80%)" if missing_frac > MISSING_DROP_THRESHOLD else "KEEP"
        print(f"  - {col:<8s}: {missing_frac * 100:6.2f}% missing  [{status}]")
        if missing_frac > MISSING_DROP_THRESHOLD:
            dropped_cols.append(col)

    if dropped_cols:
        print(f"\nDropped sparse column(s): {dropped_cols}")
        merged = merged.drop(columns=dropped_cols)
    else:
        print("\nNo columns exceeded the 80% missing threshold.")

    if "PM2.5" not in merged.columns:
        raise ValueError("Target column 'PM2.5' was missing or dropped (>80% missing).")

    # Linearly interpolate remaining gaps in both directions.
    remaining_before = int(merged.isna().sum().sum())
    merged = merged.interpolate(method="linear", limit_direction="both")
    remaining_after = int(merged.isna().sum().sum())
    print(
        f"Linearly interpolated {remaining_before - remaining_after} missing value(s); "
        f"remaining NaNs: {remaining_after}."
    )
    if remaining_after:
        raise ValueError(
            "NaN values remain after interpolation. Inspect columns: "
            f"{merged.columns[merged.isna().any()].tolist()}"
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / f"{station}_daily_clean.csv"
    out_df = merged.reset_index()
    out_df["date"] = out_df["date"].dt.strftime("%Y-%m-%d")
    out_df.to_csv(out_path, index=False)

    print(
        f"\nSaved cleaned dataset to {out_path} "
        f"({len(out_df)} daily rows, {len(out_df.columns) - 1} feature columns)."
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge and clean CPCB yearly exports.")
    parser.add_argument(
        "--station",
        default="worli",
        help="Station filename prefix in raw_data/ (default: worli)",
    )
    args = parser.parse_args()
    merge_and_clean(station=args.station.strip().lower())


if __name__ == "__main__":
    main()
