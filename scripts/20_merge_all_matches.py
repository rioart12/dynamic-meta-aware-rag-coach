"""Tahap 12: Merge All Matches & Drafts
======================================
Menggabungkan seluruh dataset pertandingan dan aksi draft dari:
1. matches.csv eksisting (57 M5 Knockout Matches, Patch 1.8.44)
2. liquipedia_matches.csv (229 Multi-Patch Pro Matches: M4, MPL ID S12, S13, S14, M6)

Menghasilkan dataset terintegrasi standar:
- mlbb_dynamic_dataset/processed/matches_extended.csv
- mlbb_dynamic_dataset/processed/drafts_extended.csv

PENTING: TIDAK ADA MODEL TRAINING/FITTING.
"""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd

# ============================================================
# PATHS & LOGGING
# ============================================================
BASE_DIR = Path(".")
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("MergeMatches")


def merge_matches_and_drafts() -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("Merging existing matches and newly collected professional matches...")

    # Load matches
    m_old = pd.read_csv(PROCESSED_DIR / "matches.csv")
    m_new = pd.read_csv(PROCESSED_DIR / "liquipedia_matches.csv")

    # Ensure consistent fields
    if "source" not in m_old.columns:
        m_old["source"] = "MLBB-API"
    if "source_url" not in m_old.columns:
        m_old["source_url"] = "https://github.com/sukirman1901/MLBB-API"
    if "season" not in m_old.columns:
        m_old["season"] = 5

    # Align columns
    common_cols = [
        "match_id", "series_id", "series_format", "tournament_id", "tournament_name",
        "season", "stage", "game_number", "date", "date_iso", "patch_version",
        "duration_seconds", "duration_str", "blue_team_name", "red_team_name",
        "winner_team_name", "winner_side", "is_blue_win",
        "blue_pick_1", "blue_pick_2", "blue_pick_3", "blue_pick_4", "blue_pick_5",
        "red_pick_1", "red_pick_2", "red_pick_3", "red_pick_4", "red_pick_5",
        "blue_picks", "red_picks", "blue_bans", "red_bans",
        "draft_complete", "vod_url", "source", "source_url"
    ]

    m_old_sub = m_old[[c for c in common_cols if c in m_old.columns]].copy()
    m_new_sub = m_new[[c for c in common_cols if c in m_new.columns]].copy()

    df_matches_all = pd.concat([m_old_sub, m_new_sub], ignore_index=True)
    df_matches_all = df_matches_all.drop_duplicates(subset=["match_id"]).reset_index(drop=True)

    # Load drafts
    d_old = pd.read_csv(PROCESSED_DIR / "drafts.csv")
    d_new = pd.read_csv(PROCESSED_DIR / "liquipedia_drafts.csv")

    draft_common = [
        "match_id", "action_order", "phase", "action_type", "team_side",
        "team_name", "hero_name", "is_team_winner", "patch_version", "tournament_name"
    ]

    d_old_sub = d_old[[c for c in draft_common if c in d_old.columns]].copy()
    d_new_sub = d_new[[c for c in draft_common if c in d_new.columns]].copy()

    df_drafts_all = pd.concat([d_old_sub, d_new_sub], ignore_index=True)
    df_drafts_all = df_drafts_all.drop_duplicates(subset=["match_id", "action_order", "team_side", "hero_name"]).reset_index(drop=True)

    out_m = PROCESSED_DIR / "matches_extended.csv"
    out_d = PROCESSED_DIR / "drafts_extended.csv"

    df_matches_all.to_csv(out_m, index=False, encoding="utf-8")
    df_drafts_all.to_csv(out_d, index=False, encoding="utf-8")

    logger.info("Saved unified matches_extended.csv: %s (%d matches)", out_m, len(df_matches_all))
    logger.info("Saved unified drafts_extended.csv: %s (%d actions)", out_d, len(df_drafts_all))

    return df_matches_all, df_drafts_all


def main():
    print()
    print("=" * 70)
    print("TAHAP 12: MERGE ALL MATCHES")
    print("=" * 70)
    print()

    df_m, df_d = merge_matches_and_drafts()

    print("UNIFIED MATCHES BY TOURNAMENT & PATCH:")
    print("-" * 70)
    print(df_m.groupby(["tournament_name", "patch_version"]).size().to_string())
    print("-" * 70)
    print(f"Total Unified Matches : {len(df_m)}")
    print(f"Total Draft Actions   : {len(df_d)}")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
