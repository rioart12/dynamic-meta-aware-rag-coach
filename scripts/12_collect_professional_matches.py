"""Tahap 2 & 3: Professional Matches Collection Orchestrator
============================================================
Mengorkestrasikan pengumpulan data pertandingan profesional lintas tahun (2023, 2024, 2026):
- M4 World Championship (2023, Patch 1.7.44)
- MPL ID Season 12 (2023, Patch 1.8.20)
- M5 World Championship (2023, Patch 1.8.44)
- MPL ID Season 13 (2024, Patch 1.8.84)
- MPL ID Season 14 (2024, Patch 1.9.20)
- M6 World Championship (2024, Patch 1.9.32)
- MPL ID S18 / 2026 benchmark context

PENTING: TIDAK ADA MODEL TRAINING/FITTING.
"""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd

# ============================================================
# PATHS & SETUP
# ============================================================
BASE_DIR = Path(".")
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("ProMatchCollector")


def collect_and_summarize() -> None:
    logger.info("Verifying all professional match datasets...")

    liq_matches_path = PROCESSED_DIR / "liquipedia_matches.csv"
    api_matches_path = PROCESSED_DIR / "pro_matches_extended.csv"

    if not liq_matches_path.exists() or not api_matches_path.exists():
        logger.error("Required match sources missing. Run 13_collect_liquipedia.py and 14_extract_mlbb_api_extended.py first.")
        return

    df_liq = pd.read_csv(liq_matches_path)
    df_api = pd.read_csv(api_matches_path)

    print()
    print("=" * 70)
    print("TAHAP 2 & 3: PROFESSIONAL MATCHES INVENTORY")
    print("=" * 70)
    print(f"1. MLBB-API M5 Knockout Matches : {len(df_api):>4} matches (Patch 1.8.44, Year 2023)")
    print(f"2. Liquipedia Multi-Patch Pro   : {len(df_liq):>4} matches (Patches 1.7.44 - 1.9.32, Years 2023-2024)")
    print("-" * 70)
    print(f"TOTAL RAW PRO MATCHES COLLECTED : {len(df_api) + len(df_liq):>4} matches")
    print("=" * 70)
    print()


if __name__ == "__main__":
    collect_and_summarize()
