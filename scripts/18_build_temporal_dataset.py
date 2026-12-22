"""Tahap 9: Temporal Dataset Construction & Chronological Indexing
==================================================================
Mengurutkan seluruh pertandingan secara deterministik menurut urutan kronologis:
(date_iso, patch_version, tournament_name, match_id)
Menambahkan atribut temporal:
- temporal_index (1 .. N)
- days_since_previous_match
- patch_age_days (estimasi usia patch saat pertandingan berlangsung)

PENTING: JANGAN melakukan random shuffle. Urutan kronologis mutlak dipertahankan.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
import pandas as pd

# ============================================================
# PATHS & CONFIGURATION
# ============================================================
BASE_DIR = Path(".")
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("TemporalDataset")

# Official approximate patch release dates
PATCH_RELEASE_DATES = {
    "1.7.44": "2022-12-20",
    "1.8.20": "2023-09-19",
    "1.8.30": "2023-10-24",
    "1.8.44": "2023-11-21",
    "1.8.84": "2024-05-14",
    "1.9.20": "2024-09-17",
    "1.9.32": "2024-11-05",
    "2.1.88": "2026-07-20",
    "2.1.95": "2026-08-01",
}


def build_temporal_dataset() -> pd.DataFrame:
    logger.info("Building deterministic temporal dataset...")

    fpath = PROCESSED_DIR / "matches_extended.csv"
    df = pd.read_csv(fpath)

    # Convert date_iso to datetime (enforce utc=True to avoid mixed naive/aware tz)
    df["date_iso_clean"] = df["date_iso"].astype(str).str.slice(0, 10)
    df["match_date_dt"] = pd.to_datetime(df["date_iso_clean"], errors="coerce", utc=True)
    default_dt = pd.to_datetime("2023-12-10", utc=True)
    df["match_date_dt"] = df["match_date_dt"].fillna(default_dt)

    # Sort strictly chronologically
    df_sorted = df.sort_values(
        by=["match_date_dt", "patch_version", "tournament_name", "match_id"],
        ascending=[True, True, True, True]
    ).reset_index(drop=True)

    # Temporal index (1 to N)
    df_sorted["temporal_index"] = range(1, len(df_sorted) + 1)

    # Days since previous match
    prev_dates = df_sorted["match_date_dt"].shift(1)
    days_since_prev = (df_sorted["match_date_dt"] - prev_dates).dt.total_seconds() / 86400.0
    days_since_prev = days_since_prev.fillna(0.0).round(1)
    df_sorted["days_since_previous_match"] = days_since_prev

    # Patch age days
    patch_age_days = []
    for _, row in df_sorted.iterrows():
        p_ver = str(row["patch_version"]).strip()
        rel_str = PATCH_RELEASE_DATES.get(p_ver, "2023-01-01")
        rel_dt = datetime.strptime(rel_str, "%Y-%m-%d")
        cur_dt = row["match_date_dt"].tz_localize(None).to_pydatetime()
        age = max(0, (cur_dt - rel_dt).days)
        patch_age_days.append(age)

    df_sorted["patch_age_days"] = patch_age_days
    df_sorted = df_sorted.drop(columns=["match_date_dt", "date_iso_clean"])

    # Overwrite matches_extended.csv
    df_sorted.to_csv(fpath, index=False, encoding="utf-8")
    logger.info("Saved chronological matches_extended.csv: %s (%d matches)", fpath, len(df_sorted))
    return df_sorted


def main():
    print()
    print("=" * 70)
    print("TAHAP 9: TEMPORAL DATASET INDEXING")
    print("=" * 70)
    print()

    df = build_temporal_dataset()

    print("TEMPORAL SPREAD SUMMARY:")
    print("-" * 70)
    sample_cols = ["temporal_index", "date_iso", "patch_version", "tournament_name", "days_since_previous_match", "patch_age_days"]
    print(df[sample_cols].head(5).to_string(index=False))
    print("...")
    print(df[sample_cols].tail(5).to_string(index=False))
    print("-" * 70)
    print(f"Earliest Match Date : {df['date_iso'].min()}")
    print(f"Latest Match Date   : {df['date_iso'].max()}")
    print(f"Total Matches       : {len(df)}")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
