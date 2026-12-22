"""Tahap 3: Patch / Meta Drift Analysis
========================================
Mendeteksi dan mengukur pergeseran meta (meta drift) antar patch:
Patch 1.8.44 (Baseline M5 Pro Tournament) -> Patch 2.1.88 (Current Season Tier List)

Menghitung:
- Delta Win Rate
- Delta Pick Rate
- Delta Ban Rate
- Delta Contest Rate
- Tier Change (e.g., B -> S)
- Transparent Drift Score Ranking

Output: mlbb_dynamic_dataset/processed/meta_drift.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# PATHS & LOGGING
# ============================================================
BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("MetaDrift")

TIER_MAP = {
    "SS": 6,
    "S": 5,
    "A": 4,
    "B": 3,
    "C": 2,
    "D": 1,
    "Unranked": 0,
}


def calculate_meta_drift() -> pd.DataFrame:
    logger.info("Loading processed datasets for meta drift calculation...")
    df_hero = pd.read_csv(DATA_DIR / "hero_meta.csv")
    df_snapshots = pd.read_csv(DATA_DIR / "meta_snapshots.csv")

    # Filter snapshots for the two reference patches
    snap_p1 = df_snapshots[df_snapshots["patch_version"] == "1.8.44"].set_index("hero_name")
    snap_p2 = df_snapshots[df_snapshots["patch_version"] == "2.1.88"].set_index("hero_name")

    drift_records = []

    for _, row in df_hero.iterrows():
        hero = row["hero_name"]
        hid = row["hero_id"]
        role = row["role_primary"]
        lane = row["lane_primary"]

        p1_entry = snap_p1.loc[hero] if hero in snap_p1.index else None
        p2_entry = snap_p2.loc[hero] if hero in snap_p2.index else None

        # Previous patch (1.8.44) metrics
        prev_patch = "1.8.44"
        prev_tier = p1_entry["tier_grade"] if p1_entry is not None else "C"
        prev_wr = p1_entry["win_rate"] if p1_entry is not None and pd.notnull(p1_entry["win_rate"]) else 0.50
        prev_pr = p1_entry["pick_rate"] if p1_entry is not None and pd.notnull(p1_entry["pick_rate"]) else 0.05
        prev_br = p1_entry["ban_rate"] if p1_entry is not None and pd.notnull(p1_entry["ban_rate"]) else 0.05
        prev_cr = p1_entry["contest_rate"] if p1_entry is not None and pd.notnull(p1_entry["contest_rate"]) else (prev_pr + prev_br)

        # Current patch (2.1.88) metrics
        curr_patch = "2.1.88"
        curr_tier = p2_entry["tier_grade"] if p2_entry is not None else row["meta_tier_current"]
        if pd.isnull(curr_tier):
            curr_tier = "D"

        curr_wr = p2_entry["win_rate"] if p2_entry is not None and pd.notnull(p2_entry["win_rate"]) else (
            row["advisor_win_rate"] if pd.notnull(row["advisor_win_rate"]) else prev_wr
        )
        curr_pr = p2_entry["pick_rate"] if p2_entry is not None and pd.notnull(p2_entry["pick_rate"]) else (
            row["advisor_pick_rate"] if pd.notnull(row["advisor_pick_rate"]) else 0.10
        )
        curr_br = p2_entry["ban_rate"] if p2_entry is not None and pd.notnull(p2_entry["ban_rate"]) else (
            row["advisor_ban_rate"] if pd.notnull(row["advisor_ban_rate"]) else 0.10
        )
        curr_cr = (curr_pr + curr_br) if (pd.notnull(curr_pr) and pd.notnull(curr_br)) else prev_cr

        # Compute Deltas
        delta_wr = round(curr_wr - prev_wr, 4)
        delta_pr = round(curr_pr - prev_pr, 4)
        delta_br = round(curr_br - prev_br, 4)
        delta_cr = round(curr_cr - prev_cr, 4)

        prev_score = TIER_MAP.get(prev_tier, 2)
        curr_score = TIER_MAP.get(curr_tier, 2)
        tier_step = curr_score - prev_score

        if tier_step > 0:
            tier_change_str = f"{prev_tier} -> {curr_tier} (+{tier_step})"
        elif tier_step < 0:
            tier_change_str = f"{prev_tier} -> {curr_tier} ({tier_step})"
        else:
            tier_change_str = f"{curr_tier} (Unchanged)"

        # Transparent Drift Magnitude Score:
        # 40% contest shift + 30% winrate shift + 30% tier shift
        drift_score = round(
            abs(delta_cr) * 40.0 +
            abs(delta_wr) * 30.0 +
            abs(tier_step / 5.0) * 30.0,
            2,
        )

        if tier_step >= 2 or delta_cr >= 0.25:
            shift_cat = "META_SURGE"
        elif tier_step <= -2 or delta_cr <= -0.25:
            shift_cat = "META_COLLAPSE"
        elif abs(tier_step) == 1 or abs(delta_cr) >= 0.10:
            shift_cat = "MODERATE_SHIFT"
        else:
            shift_cat = "STABLE"

        drift_records.append({
            "hero_id": hid,
            "hero": hero,
            "role": role,
            "lane": lane,
            "previous_patch": prev_patch,
            "current_patch": curr_patch,
            "prev_tier": prev_tier,
            "current_tier": curr_tier,
            "tier_change": tier_change_str,
            "tier_step_delta": tier_step,
            "delta_win_rate": delta_wr,
            "delta_pick_rate": delta_pr,
            "delta_ban_rate": delta_br,
            "delta_contest_rate": delta_cr,
            "drift_score": drift_score,
            "shift_category": shift_cat,
        })

    df_drift = pd.DataFrame(drift_records)
    df_drift = df_drift.sort_values(by="drift_score", ascending=False).reset_index(drop=True)
    df_drift["drift_rank"] = np.arange(1, len(df_drift) + 1)

    return df_drift


def main():
    print()
    print("=" * 70)
    print("TAHAP 3: PATCH / META DRIFT ANALYSIS")
    print("=" * 70)
    print()

    df_drift = calculate_meta_drift()
    out_path = DATA_DIR / "meta_drift.csv"
    df_drift.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved meta drift dataset: %s (%d rows)", out_path, len(df_drift))

    print()
    print("TOP 10 BIGGEST META SHIFTERS:")
    print("-" * 70)
    cols = ["drift_rank", "hero", "role", "tier_change", "delta_contest_rate", "drift_score", "shift_category"]
    print(df_drift[cols].head(10).to_string(index=False))

    print()
    print("SUMMARY BY SHIFT CATEGORY:")
    print("-" * 70)
    print(df_drift["shift_category"].value_counts().to_string())
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
