"""Tahap 6: Match Quality Filter & Categorization
=================================================
Mengevaluasi dan mengklasifikasikan seluruh pertandingan yang terkumpul ke dalam:
- COMPLETE : Memiliki tanggal, turnamen, tim blue/red, pemenang, dan draft 5v5 lengkap (5 picks blue & 5 picks red).
- PARTIAL  : Memiliki skor/pemenang tetapi draft atau metadata tidak lengkap.
- INVALID  : Data korup atau tidak dapat direkonstruksi.

Output: mlbb_dynamic_dataset/processed/match_quality.csv
PENTING: JANGAN menghapus kategori PARTIAL (tetap disimpan untuk transparansi).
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
logger = logging.getLogger("MatchQualityFilter")


def evaluate_match_quality() -> pd.DataFrame:
    logger.info("Evaluating quality across all collected matches...")

    # Load both sources
    liq_path = PROCESSED_DIR / "liquipedia_matches.csv"
    api_path = PROCESSED_DIR / "pro_matches_extended.csv"

    records = []
    if api_path.exists():
        records.append(pd.read_csv(api_path))
    if liq_path.exists():
        records.append(pd.read_csv(liq_path))

    df_all = pd.concat(records, ignore_index=True)

    quality_rows = []

    for _, row in df_all.iterrows():
        mid = row["match_id"]
        source = row.get("source", "Unknown")

        missing_fields = []

        if pd.isnull(row.get("date")) or str(row.get("date")).strip() == "":
            missing_fields.append("date")
        if pd.isnull(row.get("tournament_name")) or str(row.get("tournament_name")).strip() == "":
            missing_fields.append("tournament_name")
        if pd.isnull(row.get("blue_team_name")) or str(row.get("blue_team_name")).strip() == "":
            missing_fields.append("blue_team_name")
        if pd.isnull(row.get("red_team_name")) or str(row.get("red_team_name")).strip() == "":
            missing_fields.append("red_team_name")
        if pd.isnull(row.get("winner_side")) or str(row.get("winner_side")).strip() == "":
            missing_fields.append("winner_side")

        b_picks = [h for h in str(row.get("blue_picks", "")).split(";") if h.strip()]
        r_picks = [h for h in str(row.get("red_picks", "")).split(";") if h.strip()]

        if len(b_picks) != 5:
            missing_fields.append(f"blue_picks_count={len(b_picks)}")
        if len(r_picks) != 5:
            missing_fields.append(f"red_picks_count={len(r_picks)}")

        # Classification
        if not missing_fields and row.get("winner_side") in ["blue", "red"]:
            quality_status = "COMPLETE"
            reason = "Full 5v5 draft recorded with valid sides, teams, and match winner."
        elif "winner_side" not in missing_fields and "tournament_name" not in missing_fields:
            quality_status = "PARTIAL"
            reason = f"Match outcome verified, but draft incomplete: {', '.join(missing_fields)}"
        else:
            quality_status = "INVALID"
            reason = f"Critical match metadata missing: {', '.join(missing_fields)}"

        quality_rows.append({
            "match_id": mid,
            "quality_status": quality_status,
            "missing_fields": ";".join(missing_fields) if missing_fields else "NONE",
            "source": source,
            "reason": reason,
        })

    df_quality = pd.DataFrame(quality_rows)
    out_path = PROCESSED_DIR / "match_quality.csv"
    df_quality.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved match quality evaluation: %s (%d matches)", out_path, len(df_quality))
    return df_quality


def main():
    print()
    print("=" * 70)
    print("TAHAP 6: MATCH QUALITY FILTER")
    print("=" * 70)
    print()

    df_quality = evaluate_match_quality()

    print("MATCH QUALITY BREAKDOWN:")
    print("-" * 70)
    print(df_quality["quality_status"].value_counts().to_string())
    print("-" * 70)
    print(f"Total Matches Evaluated : {len(df_quality)}")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
