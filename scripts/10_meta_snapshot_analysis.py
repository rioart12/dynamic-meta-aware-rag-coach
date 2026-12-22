"""Tahap 6 & 7: Meta Snapshot Transition & Pro vs Ranked Meta Gap Analysis
==========================================================================
Script ini menganalisis:
1. Meta Transition across patches (Patch 1.8.44 M5 Pro -> Patch 2.1.88 Ranked Advisor)
   - Delta Win Rate, Pick Rate, Ban Rate, Contest Rate, Tier Change
   - Most Changed Heroes vs Most Stable Heroes
   - Menyimpan: mlbb_dynamic_dataset/processed/meta_transition.csv
2. Pro vs Ranked Meta Gap
   - Menghitung disparitas prioritas antara ranah turnamen profesional vs ranked publik
   - Pick Rate Gap, Ban Rate Gap, Win Rate Gap, Tier Gap
   - Identifikasi 'Hidden OP' (Pro priority > Ranked) vs 'Overrated' (Ranked priority > Pro)
   - Menyimpan: mlbb_dynamic_dataset/processed/pro_ranked_meta_gap.csv

PENTING: TIDAK ADA PROSES MODEL FITTING/TRAINING.
"""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# PATHS & SETUP
# ============================================================
BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("MetaSnapshotAnalysis")

TIER_NUMERIC = {
    "SS": 6,
    "S": 5,
    "A": 4,
    "B": 3,
    "C": 2,
    "D": 1,
    "Unranked": 0,
}


def analyze_meta_transition() -> pd.DataFrame:
    logger.info("Computing multi-patch meta transitions...")
    df_hero = pd.read_csv(DATA_DIR / "hero_meta.csv")
    df_snaps = pd.read_csv(DATA_DIR / "meta_snapshots.csv")

    snap_p1 = df_snaps[df_snaps["patch_version"] == "1.8.44"].set_index("hero_name")
    snap_p2 = df_snaps[df_snaps["patch_version"] == "2.1.88"].set_index("hero_name")

    rows = []

    for _, h in df_hero.iterrows():
        hero = h["hero_name"]
        hid = h["hero_id"]
        role = h["role_primary"]
        lane = h["lane_primary"]

        p1 = snap_p1.loc[hero] if hero in snap_p1.index else None
        p2 = snap_p2.loc[hero] if hero in snap_p2.index else None

        # Previous (1.8.44)
        prev_patch = "1.8.44"
        prev_tier = p1["tier_grade"] if p1 is not None else "C"
        prev_wr = p1["win_rate"] if p1 is not None and pd.notnull(p1["win_rate"]) else 0.50
        prev_pr = p1["pick_rate"] if p1 is not None and pd.notnull(p1["pick_rate"]) else (
            h["pro_pick_rate"] if pd.notnull(h["pro_pick_rate"]) else 0.05
        )
        prev_br = p1["ban_rate"] if p1 is not None and pd.notnull(p1["ban_rate"]) else (
            h["pro_ban_rate"] if pd.notnull(h["pro_ban_rate"]) else 0.05
        )
        prev_cr = (prev_pr + prev_br)

        # Current (2.1.88)
        curr_patch = "2.1.88"
        curr_tier = p2["tier_grade"] if p2 is not None else h["meta_tier_current"]
        if pd.isnull(curr_tier):
            curr_tier = "D"

        curr_wr = p2["win_rate"] if p2 is not None and pd.notnull(p2["win_rate"]) else (
            h["advisor_win_rate"] if pd.notnull(h["advisor_win_rate"]) else prev_wr
        )
        curr_pr = p2["pick_rate"] if p2 is not None and pd.notnull(p2["pick_rate"]) else (
            h["advisor_pick_rate"] if pd.notnull(h["advisor_pick_rate"]) else 0.10
        )
        curr_br = p2["ban_rate"] if p2 is not None and pd.notnull(p2["ban_rate"]) else (
            h["advisor_ban_rate"] if pd.notnull(h["advisor_ban_rate"]) else 0.10
        )
        curr_cr = (curr_pr + curr_br)

        delta_wr = round(float(curr_wr - prev_wr), 4)
        delta_pr = round(float(curr_pr - prev_pr), 4)
        delta_br = round(float(curr_br - prev_br), 4)
        delta_cr = round(float(curr_cr - prev_cr), 4)

        prev_score = TIER_NUMERIC.get(prev_tier, 2)
        curr_score = TIER_NUMERIC.get(curr_tier, 2)
        tier_step = curr_score - prev_score

        if tier_step > 0:
            tier_change_str = f"{prev_tier} -> {curr_tier} (+{tier_step})"
        elif tier_step < 0:
            tier_change_str = f"{prev_tier} -> {curr_tier} ({tier_step})"
        else:
            tier_change_str = f"{curr_tier} (Unchanged)"

        # Transparent transition magnitude score (0 - 100)
        transition_magnitude = round(
            abs(delta_cr) * 45.0 + abs(delta_wr) * 25.0 + abs(tier_step / 5.0) * 30.0,
            2,
        )

        if transition_magnitude >= 35.0:
            stability = "HIGHLY_DISRUPTED"
        elif transition_magnitude >= 15.0:
            stability = "MODERATE_DRIFT"
        else:
            stability = "HIGHLY_STABLE"

        rows.append({
            "hero_id": hid,
            "hero_name": hero,
            "role": role,
            "lane": lane,
            "previous_patch": prev_patch,
            "current_patch": curr_patch,
            "prev_tier": prev_tier,
            "current_tier": curr_tier,
            "tier_change": tier_change_str,
            "tier_step_delta": tier_step,
            "prev_win_rate": prev_wr,
            "current_win_rate": curr_wr,
            "delta_win_rate": delta_wr,
            "prev_pick_rate": prev_pr,
            "current_pick_rate": curr_pr,
            "delta_pick_rate": delta_pr,
            "prev_ban_rate": prev_br,
            "current_ban_rate": curr_br,
            "delta_ban_rate": delta_br,
            "prev_contest_rate": prev_cr,
            "current_contest_rate": curr_cr,
            "delta_contest_rate": delta_cr,
            "transition_score": transition_magnitude,
            "stability_class": stability,
        })

    df_trans = pd.DataFrame(rows)
    df_trans = df_trans.sort_values(by="transition_score", ascending=False).reset_index(drop=True)
    df_trans["transition_rank"] = np.arange(1, len(df_trans) + 1)
    return df_trans


def analyze_pro_vs_ranked_gap(df_hero: pd.DataFrame) -> pd.DataFrame:
    logger.info("Computing Pro vs. Ranked Meta Disparity Gap...")

    # We evaluate heroes that have observed tournament pro data
    pro_contested = df_hero[df_hero["pro_contest_rate"].notnull() & (df_hero["pro_contest_rate"] > 0)].copy()

    gap_rows = []

    for _, h in pro_contested.iterrows():
        hero = h["hero_name"]
        hid = h["hero_id"]
        role = h["role_primary"]
        lane = h["lane_primary"]

        pro_wr = h["pro_win_rate"] if pd.notnull(h["pro_win_rate"]) else 0.50
        pro_pr = h["pro_pick_rate"] if pd.notnull(h["pro_pick_rate"]) else 0.05
        pro_br = h["pro_ban_rate"] if pd.notnull(h["pro_ban_rate"]) else 0.05
        pro_cr = h["pro_contest_rate"] if pd.notnull(h["pro_contest_rate"]) else (pro_pr + pro_br)
        pro_tier = h["meta_tier_current"]  # Baseline tier or current tier

        # Ranked / Public Advisor stats
        has_direct_advisor = pd.notnull(h["advisor_pick_rate"])
        ranked_pr = h["advisor_pick_rate"] if has_direct_advisor else 0.15
        ranked_br = h["advisor_ban_rate"] if has_direct_advisor else 0.10
        ranked_wr = h["advisor_win_rate"] if has_direct_advisor else 0.50
        ranked_cr = (ranked_pr + ranked_br)
        ranked_tier = h["meta_tier_current"]

        pick_gap = round(float(pro_pr - ranked_pr), 4)
        ban_gap = round(float(pro_br - ranked_br), 4)
        contest_gap = round(float(pro_cr - ranked_cr), 4)
        win_gap = round(float(pro_wr - ranked_wr), 4)

        pro_tier_score = TIER_NUMERIC.get(h["meta_tier_current"], 2)
        ranked_tier_score = TIER_NUMERIC.get(ranked_tier, 2)
        tier_gap = pro_tier_score - ranked_tier_score

        # Identify Hidden OP vs Overrated
        if pro_cr >= 0.60 and ranked_cr <= 0.35:
            classification = "HIDDEN_OP_PRO_PRIORITY"
            rationale = "High contest in pro tournaments, but under-utilized in public ranked meta."
        elif pro_cr <= 0.15 and ranked_cr >= 0.40:
            classification = "OVERRATED_RANKED_FAVORITE"
            rationale = "Frequently picked/banned in ranked, but passed over by pro teams."
        elif pro_wr >= 0.60 and pro_cr >= 0.40:
            classification = "DOMINANT_COMPETITIVE_STAPLE"
            rationale = "Proven tournament winner with high sample size and win rate."
        else:
            classification = "ALIGNED_OR_NICHE"
            rationale = "Consistent priority across competitive and ranked environments or situational pick."

        gap_rows.append({
            "hero_id": hid,
            "hero_name": hero,
            "role": role,
            "lane": lane,
            "pro_contest_rate": round(float(pro_cr), 4),
            "ranked_contest_rate": round(float(ranked_cr), 4),
            "contest_rate_gap": contest_gap,
            "pro_pick_rate": round(float(pro_pr), 4),
            "ranked_pick_rate": round(float(ranked_pr), 4),
            "pick_rate_gap": pick_gap,
            "pro_ban_rate": round(float(pro_br), 4),
            "ranked_ban_rate": round(float(ranked_br), 4),
            "ban_rate_gap": ban_gap,
            "pro_win_rate": round(float(pro_wr), 4),
            "ranked_win_rate": round(float(ranked_wr), 4),
            "win_rate_gap": win_gap,
            "meta_classification": classification,
            "analytical_rationale": rationale,
        })

    df_gap = pd.DataFrame(gap_rows)
    df_gap = df_gap.sort_values(by="contest_rate_gap", ascending=False).reset_index(drop=True)
    return df_gap


def main():
    print()
    print("=" * 70)
    print("TAHAP 6 & 7: META TRANSITION & PRO VS RANKED GAP ANALYSIS")
    print("=" * 70)
    print()

    df_hero = pd.read_csv(DATA_DIR / "hero_meta.csv")

    # 1. Meta Transition Analysis
    df_trans = analyze_meta_transition()
    trans_out = DATA_DIR / "meta_transition.csv"
    df_trans.to_csv(trans_out, index=False, encoding="utf-8")
    logger.info("Saved meta transitions: %s (%d rows)", trans_out, len(df_trans))

    # 2. Pro vs Ranked Gap Analysis
    df_gap = analyze_pro_vs_ranked_gap(df_hero)
    gap_out = DATA_DIR / "pro_ranked_meta_gap.csv"
    df_gap.to_csv(gap_out, index=False, encoding="utf-8")
    logger.info("Saved pro vs ranked gap: %s (%d rows)", gap_out, len(df_gap))

    print()
    print("TOP 5 MOST DISRUPTED HEROES (META TRANSITION):")
    print("-" * 70)
    print(df_trans[["transition_rank", "hero_name", "tier_change", "delta_contest_rate", "transition_score"]].head(5).to_string(index=False))

    print()
    print("TOP 5 MOST STABLE HEROES (META TRANSITION):")
    print("-" * 70)
    print(df_trans[["transition_rank", "hero_name", "tier_change", "delta_contest_rate", "transition_score"]].tail(5).to_string(index=False))

    print()
    print("PRO VS RANKED DISPARITY SUMMARY:")
    print("-" * 70)
    print(df_gap["meta_classification"].value_counts().to_string())
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
