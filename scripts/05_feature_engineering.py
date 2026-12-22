"""Tahap 5: Candidate Feature Engineering Design
=================================================
Membangun candidate feature set untuk supervised ML (XGBoost draft/win predictor)
dan mendokumentasikan Feature Dictionary secara formal.

PENTING: Script ini HANYA melakukan konstruksi matriks fitur dan dokumentasi.
TIDAK ADA PROSES MODEL FITTING/TRAINING.

Outputs:
- reports/feature_dictionary.csv
- mlbb_dynamic_dataset/processed/candidate_features.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd

# ============================================================
# PATHS & SETUP
# ============================================================
BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("FeatureEngineering")

TIER_WEIGHTS = {"S": 5.0, "A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0, "Unranked": 1.0}


def build_candidate_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    matches_file = DATA_DIR / "matches_extended.csv" if (DATA_DIR / "matches_extended.csv").exists() else DATA_DIR / "matches.csv"
    df_matches = pd.read_csv(matches_file)
    logger.info("Loaded %d matches from %s", len(df_matches), matches_file.name)
    df_hero = pd.read_csv(DATA_DIR / "hero_meta.csv").set_index("hero_name")
    df_patches = pd.read_csv(DATA_DIR / "patch_changes.csv")

    # Build patch adjustments index by hero and type for Patch 1.8.44
    patch_1844 = df_patches[df_patches["patch_version"] == "1.8.44"]
    buffed_heroes = set(patch_1844[patch_1844["change_type"] == "buff"]["target_name"])
    nerfed_heroes = set(patch_1844[patch_1844["change_type"] == "nerf"]["target_name"])
    revamped_heroes = set(patch_1844[patch_1844["change_type"] == "revamp"]["target_name"])
    adjusted_heroes = set(patch_1844["target_name"])

    # Build counter lookup
    hero_counters = {}
    for hname, row in df_hero.iterrows():
        cntrs = str(row["top_counters"])
        if pd.notnull(cntrs) and cntrs != "nan":
            hero_counters[hname] = [c.split(" (")[0].strip() for c in cntrs.split("; ")]
        else:
            hero_counters[hname] = []

    feature_rows = []
    dictionary_entries: List[Dict[str, str]] = []

    for _, m in df_matches.iterrows():
        b_picks = [h.strip() for h in str(m["blue_picks"]).split(";") if h.strip()]
        r_picks = [h.strip() for h in str(m["red_picks"]).split(";") if h.strip()]
        b_bans = [h.strip() for h in str(m["blue_bans"]).split(";") if h.strip()]
        r_bans = [h.strip() for h in str(m["red_bans"]).split(";") if h.strip()]

        row_feat: Dict[str, any] = {
            "match_id": m["match_id"],
            "series_id": m["series_id"],
            "patch_version": m["patch_version"],
            # Target
            "is_blue_win": int(m["is_blue_win"]),
        }

        # -----------------------------------------------------
        # 1. Draft Features
        # -----------------------------------------------------
        b_roles = [df_hero.loc[h]["role_primary"] for h in b_picks if h in df_hero.index]
        r_roles = [df_hero.loc[h]["role_primary"] for h in r_picks if h in df_hero.index]

        for role in ["Tank", "Fighter", "Assassin", "Mage", "Marksman", "Support"]:
            row_feat[f"blue_has_{role.lower()}"] = int(role in b_roles)
            row_feat[f"red_has_{role.lower()}"] = int(role in r_roles)

        row_feat["blue_distinct_role_count"] = len(set(b_roles))
        row_feat["red_distinct_role_count"] = len(set(r_roles))
        row_feat["diff_distinct_role_count"] = len(set(b_roles)) - len(set(r_roles))

        row_feat["blue_duplicate_roles"] = len(b_roles) - len(set(b_roles))
        row_feat["red_duplicate_roles"] = len(r_roles) - len(set(r_roles))

        b_tiers = [df_hero.loc[h]["meta_tier_current"] for h in b_picks if h in df_hero.index]
        r_tiers = [df_hero.loc[h]["meta_tier_current"] for h in r_picks if h in df_hero.index]

        row_feat["blue_tier_s_count"] = b_tiers.count("S")
        row_feat["blue_tier_a_count"] = b_tiers.count("A")
        row_feat["red_tier_s_count"] = r_tiers.count("S")
        row_feat["red_tier_a_count"] = r_tiers.count("A")
        row_feat["diff_tier_s_count"] = b_tiers.count("S") - r_tiers.count("S")
        row_feat["diff_tier_s_a_count"] = (b_tiers.count("S") + b_tiers.count("A")) - (r_tiers.count("S") + r_tiers.count("A"))

        # -----------------------------------------------------
        # 2. Hero Meta Base Stats Aggregations
        # -----------------------------------------------------
        b_hp = sum(df_hero.loc[h]["base_hp"] for h in b_picks if h in df_hero.index and pd.notnull(df_hero.loc[h]["base_hp"]))
        r_hp = sum(df_hero.loc[h]["base_hp"] for h in r_picks if h in df_hero.index and pd.notnull(df_hero.loc[h]["base_hp"]))
        row_feat["blue_total_base_hp"] = b_hp
        row_feat["red_total_base_hp"] = r_hp
        row_feat["diff_total_base_hp"] = b_hp - r_hp

        b_atk = sum(df_hero.loc[h]["base_physical_attack"] for h in b_picks if h in df_hero.index and pd.notnull(df_hero.loc[h]["base_physical_attack"]))
        r_atk = sum(df_hero.loc[h]["base_physical_attack"] for h in r_picks if h in df_hero.index and pd.notnull(df_hero.loc[h]["base_physical_attack"]))
        row_feat["blue_total_phys_atk"] = b_atk
        row_feat["red_total_phys_atk"] = r_atk
        row_feat["diff_total_phys_atk"] = b_atk - r_atk

        b_pro_wr = np.nanmean([df_hero.loc[h]["pro_win_rate"] for h in b_picks if h in df_hero.index and pd.notnull(df_hero.loc[h]["pro_win_rate"])])
        r_pro_wr = np.nanmean([df_hero.loc[h]["pro_win_rate"] for h in r_picks if h in df_hero.index and pd.notnull(df_hero.loc[h]["pro_win_rate"])])
        row_feat["blue_avg_pro_wr"] = round(float(b_pro_wr if not np.isnan(b_pro_wr) else 0.50), 4)
        row_feat["red_avg_pro_wr"] = round(float(r_pro_wr if not np.isnan(r_pro_wr) else 0.50), 4)
        row_feat["diff_avg_pro_wr"] = round(row_feat["blue_avg_pro_wr"] - row_feat["red_avg_pro_wr"], 4)

        b_pro_cr = np.nanmean([df_hero.loc[h]["pro_contest_rate"] for h in b_picks if h in df_hero.index and pd.notnull(df_hero.loc[h]["pro_contest_rate"])])
        r_pro_cr = np.nanmean([df_hero.loc[h]["pro_contest_rate"] for h in r_picks if h in df_hero.index and pd.notnull(df_hero.loc[h]["pro_contest_rate"])])
        row_feat["blue_avg_pro_contest_rate"] = round(float(b_pro_cr if not np.isnan(b_pro_cr) else 0.10), 4)
        row_feat["red_avg_pro_contest_rate"] = round(float(r_pro_cr if not np.isnan(r_pro_cr) else 0.10), 4)
        row_feat["diff_avg_pro_contest_rate"] = round(row_feat["blue_avg_pro_contest_rate"] - row_feat["red_avg_pro_contest_rate"], 4)

        # -----------------------------------------------------
        # 3. Patch Features
        # -----------------------------------------------------
        row_feat["blue_buffed_count"] = sum(1 for h in b_picks if h in buffed_heroes)
        row_feat["red_buffed_count"] = sum(1 for h in r_picks if h in buffed_heroes)
        row_feat["blue_nerfed_count"] = sum(1 for h in b_picks if h in nerfed_heroes)
        row_feat["red_nerfed_count"] = sum(1 for h in r_picks if h in nerfed_heroes)
        row_feat["blue_adjusted_count"] = sum(1 for h in b_picks if h in adjusted_heroes)
        row_feat["red_adjusted_count"] = sum(1 for h in r_picks if h in adjusted_heroes)
        row_feat["diff_buffed_count"] = row_feat["blue_buffed_count"] - row_feat["red_buffed_count"]
        row_feat["diff_nerfed_count"] = row_feat["blue_nerfed_count"] - row_feat["red_nerfed_count"]

        # -----------------------------------------------------
        # 4. Composition & Counter Features
        # -----------------------------------------------------
        # Counter Advantage: How many times Blue heroes counter Red heroes vs Red counters Blue
        blue_counter_hits = sum(1 for b in b_picks for r in r_picks if b in hero_counters.get(r, []))
        red_counter_hits = sum(1 for r in r_picks for b in b_picks if r in hero_counters.get(b, []))
        row_feat["blue_counter_hits"] = blue_counter_hits
        row_feat["red_counter_hits"] = red_counter_hits
        row_feat["net_counter_advantage"] = blue_counter_hits - red_counter_hits

        # Meta Strength Index: Sum of (Tier Weight * Contest Rate)
        b_ms = sum(TIER_WEIGHTS.get(df_hero.loc[h]["meta_tier_current"], 2.0) * (df_hero.loc[h]["pro_contest_rate"] if pd.notnull(df_hero.loc[h]["pro_contest_rate"]) else 0.1) for h in b_picks if h in df_hero.index)
        r_ms = sum(TIER_WEIGHTS.get(df_hero.loc[h]["meta_tier_current"], 2.0) * (df_hero.loc[h]["pro_contest_rate"] if pd.notnull(df_hero.loc[h]["pro_contest_rate"]) else 0.1) for h in r_picks if h in df_hero.index)
        row_feat["blue_meta_strength_idx"] = round(b_ms, 3)
        row_feat["red_meta_strength_idx"] = round(r_ms, 3)
        row_feat["diff_meta_strength_idx"] = round(b_ms - r_ms, 3)

        feature_rows.append(row_feat)

    df_candidates = pd.DataFrame(feature_rows)

    # ---------------------------------------------------------
    # Feature Dictionary Documentation
    # ---------------------------------------------------------
    feature_meta_definitions = [
        ("is_blue_win", "matches.csv", "Binary Target label: 1 if Blue side wins match, 0 if Red wins", "Binary Target", "winner_side == 'blue'", "None (Explicit Target)"),
        ("blue_has_tank", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Blue team selected a Tank", "Binary Flag", "role in blue_roles", "None (Known at draft end)"),
        ("red_has_tank", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Red team selected a Tank", "Binary Flag", "role in red_roles", "None (Known at draft end)"),
        ("blue_has_marksman", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Blue team selected a Marksman", "Binary Flag", "role in blue_roles", "None (Known at draft end)"),
        ("red_has_marksman", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Red team selected a Marksman", "Binary Flag", "role in red_roles", "None (Known at draft end)"),
        ("blue_has_mage", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Blue team selected a Mage", "Binary Flag", "role in blue_roles", "None (Known at draft end)"),
        ("red_has_mage", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Red team selected a Mage", "Binary Flag", "role in red_roles", "None (Known at draft end)"),
        ("blue_has_fighter", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Blue team selected a Fighter", "Binary Flag", "role in blue_roles", "None (Known at draft end)"),
        ("red_has_fighter", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Red team selected a Fighter", "Binary Flag", "role in red_roles", "None (Known at draft end)"),
        ("blue_has_assassin", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Blue team selected an Assassin", "Binary Flag", "role in blue_roles", "None (Known at draft end)"),
        ("red_has_assassin", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Red team selected an Assassin", "Binary Flag", "role in red_roles", "None (Known at draft end)"),
        ("blue_has_support", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Blue team selected a Support", "Binary Flag", "role in blue_roles", "None (Known at draft end)"),
        ("red_has_support", "drafts.csv/hero_meta.csv", "Binary flag indicating whether Red team selected a Support", "Binary Flag", "role in red_roles", "None (Known at draft end)"),
        ("blue_distinct_role_count", "drafts.csv", "Count of distinct primary roles present on Blue team", "Integer", "len(set(blue_roles))", "None"),
        ("red_distinct_role_count", "drafts.csv", "Count of distinct primary roles present on Red team", "Integer", "len(set(red_roles))", "None"),
        ("diff_distinct_role_count", "Derived", "Difference in role diversity between Blue and Red teams", "Integer", "blue_distinct - red_distinct", "None"),
        ("blue_duplicate_roles", "drafts.csv", "Number of overlapping roles in Blue team composition", "Integer", "5 - distinct_roles", "None"),
        ("red_duplicate_roles", "drafts.csv", "Number of overlapping roles in Red team composition", "Integer", "5 - distinct_roles", "None"),
        ("blue_tier_s_count", "hero_meta.csv", "Number of Tier S meta heroes drafted by Blue", "Integer", "count(tier == 'S')", "None"),
        ("red_tier_s_count", "hero_meta.csv", "Number of Tier S meta heroes drafted by Red", "Integer", "count(tier == 'S')", "None"),
        ("blue_tier_a_count", "hero_meta.csv", "Number of Tier A meta heroes drafted by Blue", "Integer", "count(tier == 'A')", "None"),
        ("red_tier_a_count", "hero_meta.csv", "Number of Tier A meta heroes drafted by Red", "Integer", "count(tier == 'A')", "None"),
        ("diff_tier_s_count", "Derived", "Difference in Tier S hero count between Blue and Red", "Integer", "blue_S - red_S", "None"),
        ("diff_tier_s_a_count", "Derived", "Difference in top-tier (S+A) hero counts between teams", "Integer", "(blue_S+A) - (red_S+A)", "None"),
        ("blue_total_base_hp", "hero_meta.csv", "Sum of base level-1 HP for all 5 Blue heroes", "Float", "sum(base_hp)", "None (Static knowledge)"),
        ("red_total_base_hp", "hero_meta.csv", "Sum of base level-1 HP for all 5 Red heroes", "Float", "sum(base_hp)", "None (Static knowledge)"),
        ("diff_total_base_hp", "Derived", "Base HP advantage of Blue team over Red team", "Float", "blue_hp - red_hp", "None"),
        ("blue_total_phys_atk", "hero_meta.csv", "Sum of base level-1 physical attack for Blue heroes", "Float", "sum(base_phys_atk)", "None (Static knowledge)"),
        ("red_total_phys_atk", "hero_meta.csv", "Sum of base level-1 physical attack for Red heroes", "Float", "sum(base_phys_atk)", "None (Static knowledge)"),
        ("diff_total_phys_atk", "Derived", "Physical attack advantage of Blue team over Red team", "Float", "blue_atk - red_atk", "None"),
        ("blue_avg_pro_wr", "hero_meta.csv", "Average historical pro tournament win rate of Blue heroes", "Float", "mean(pro_win_rate)", "Potential in-sample leakage if calculated over test set"),
        ("red_avg_pro_wr", "hero_meta.csv", "Average historical pro tournament win rate of Red heroes", "Float", "mean(pro_win_rate)", "Potential in-sample leakage if calculated over test set"),
        ("diff_avg_pro_wr", "Derived", "Difference in average hero tournament win rates", "Float", "blue_wr - red_wr", "Potential in-sample leakage if calculated over test set"),
        ("blue_avg_pro_contest_rate", "hero_meta.csv", "Average pro tournament contest rate of Blue heroes", "Float", "mean(contest_rate)", "None if pre-computed on prior period"),
        ("red_avg_pro_contest_rate", "hero_meta.csv", "Average pro tournament contest rate of Red heroes", "Float", "mean(contest_rate)", "None if pre-computed on prior period"),
        ("diff_avg_pro_contest_rate", "Derived", "Difference in average contest priority between teams", "Float", "blue_cr - red_cr", "None"),
        ("blue_buffed_count", "patch_changes.csv", "Count of Blue heroes buffed in active patch notes", "Integer", "sum(is_buffed)", "None (Known pre-match)"),
        ("red_buffed_count", "patch_changes.csv", "Count of Red heroes buffed in active patch notes", "Integer", "sum(is_buffed)", "None (Known pre-match)"),
        ("blue_nerfed_count", "patch_changes.csv", "Count of Blue heroes nerfed in active patch notes", "Integer", "sum(is_nerfed)", "None (Known pre-match)"),
        ("red_nerfed_count", "patch_changes.csv", "Count of Red heroes nerfed in active patch notes", "Integer", "sum(is_nerfed)", "None (Known pre-match)"),
        ("blue_adjusted_count", "patch_changes.csv", "Count of Blue heroes adjusted in active patch notes", "Integer", "sum(is_adjusted)", "None (Known pre-match)"),
        ("red_adjusted_count", "patch_changes.csv", "Count of Red heroes adjusted in active patch notes", "Integer", "sum(is_adjusted)", "None (Known pre-match)"),
        ("diff_buffed_count", "Derived", "Net buff advantage between Blue and Red teams", "Integer", "blue_buff - red_buff", "None"),
        ("diff_nerfed_count", "Derived", "Net nerf difference between Blue and Red teams", "Integer", "blue_nerf - red_nerf", "None"),
        ("blue_counter_hits", "hero_meta.csv", "Number of times Blue heroes counter enemy Red heroes", "Integer", "sum(blue_counters_red)", "Potential leakage if counter matrix includes test set"),
        ("red_counter_hits", "hero_meta.csv", "Number of times Red heroes counter enemy Blue heroes", "Integer", "sum(red_counters_blue)", "Potential leakage if counter matrix includes test set"),
        ("net_counter_advantage", "Derived", "Net head-to-head counter advantage of Blue vs Red", "Integer", "blue_hits - red_hits", "Potential leakage if counter matrix includes test set"),
        ("blue_meta_strength_idx", "Derived", "Weighted meta strength score for Blue composition", "Float", "sum(tier_weight * contest_rate)", "None if historical"),
        ("red_meta_strength_idx", "Derived", "Weighted meta strength score for Red composition", "Float", "sum(tier_weight * contest_rate)", "None if historical"),
        ("diff_meta_strength_idx", "Derived", "Net meta strength differential between teams", "Float", "blue_idx - red_idx", "None if historical"),
    ]

    df_dict = pd.DataFrame(feature_meta_definitions, columns=[
        "feature_name", "source", "definition", "type", "calculation", "possible_leakage"
    ])

    return df_candidates, df_dict


def main():
    print()
    print("=" * 70)
    print("TAHAP 5: CANDIDATE FEATURE ENGINEERING DESIGN")
    print("=" * 70)
    print()

    df_candidates, df_dict = build_candidate_features()

    out_candidates = DATA_DIR / "candidate_features.csv"
    out_dict = REPORTS_DIR / "feature_dictionary.csv"

    df_candidates.to_csv(out_candidates, index=False, encoding="utf-8")
    df_dict.to_csv(out_dict, index=False, encoding="utf-8")

    logger.info("Saved candidate features: %s (%d rows, %d cols)", out_candidates, len(df_candidates), len(df_candidates.columns))
    logger.info("Saved feature dictionary: %s (%d features documented)", out_dict, len(df_dict))

    print()
    print(f"Total Candidate Features Documented : {len(df_dict)}")
    print(f"Candidate Feature Matrix Shape      : {df_candidates.shape}")
    print()
    print("SAMPLE FEATURE DICTIONARY ENTRIES:")
    print("-" * 70)
    print(df_dict[["feature_name", "type", "possible_leakage"]].head(8).to_string(index=False))
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
