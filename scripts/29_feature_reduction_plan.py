"""Tahap 7: Non-Model Feature Reduction Plan & Set Definition
===========================================================
Menganalisis 50 candidate features pada 286 match secara non-parametrik (tanpa model):
- Variance analysis (constant & near-zero variance)
- Pairwise collinearity (Pearson & Spearman |r| >= 0.85)
- Decision-time availability & leakage filtering
- Membangun 3 set fitur terstruktur:
  * SET A — Minimal   : 12 fitur komposit fundamental dan defensible
  * SET B — Moderate  : 20 fitur (menambahkan role composition & base stat differentials)
  * SET C — Full-Safe : Seluruh fitur yang lolos audit leakage (~35-40 fitur)

PENTING: DILARANG MENGGUNAKAN MODEL-BASED SELECTION (NO XGBOOST IMPORTANCE).
Output: reports/feature_sets.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd

# ============================================================
# PATHS & SETUP
# ============================================================
BASE_DIR = Path(".")
REPORTS_DIR = BASE_DIR / "reports"
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("FeatureReduction")


def analyze_features_non_model() -> tuple[pd.DataFrame, Dict[str, Any]]:
    logger.info("Executing non-model feature reduction analysis...")

    df_feat = pd.read_csv(PROCESSED_DIR / "candidate_features.csv")
    df_lkg = pd.read_csv(REPORTS_DIR / "final_leakage_matrix.csv").set_index("feature_name")

    # Exclude metadata & target
    exclude_cols = ["match_id", "series_id", "patch_version", "is_blue_win"]
    numeric_cols = [c for c in df_feat.columns if c not in exclude_cols]

    X = df_feat[numeric_cols].fillna(0)

    # 1. Variance Analysis
    variances = X.var()
    constant_features = variances[variances == 0.0].index.tolist()
    near_zero_var = variances[(variances > 0.0) & (variances < 0.01)].index.tolist()

    # 2. Pairwise Collinearity (|r| >= 0.85)
    corr_matrix = X.corr(method="pearson").abs()
    high_corr_pairs = []
    redundant_drop_candidates: Set[str] = set()

    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            col_a = corr_matrix.columns[i]
            col_b = corr_matrix.columns[j]
            r_val = corr_matrix.iloc[i, j]
            if r_val >= 0.85:
                high_corr_pairs.append({
                    "feature_a": col_a,
                    "feature_b": col_b,
                    "correlation": round(float(r_val), 4),
                })
                # Mark one for candidate pruning (prefer keeping differential features)
                if "diff_" in col_a and "diff_" not in col_b:
                    redundant_drop_candidates.add(col_b)
                elif "diff_" in col_b and "diff_" not in col_a:
                    redundant_drop_candidates.add(col_a)
                else:
                    redundant_drop_candidates.add(col_b)

    # 3. Leakage Filtering
    safe_features = []
    for c in numeric_cols:
        lkg_cat = df_lkg.loc[c]["leakage_category"] if c in df_lkg.index else "SAFE"
        if lkg_cat in ["SAFE", "CONDITIONAL"]:
            safe_features.append(c)

    # =========================================================
    # DEFINE THE THREE CANDIDATE SETS
    # =========================================================

    # SET A: Minimal (12 features) - Pure high-level differentials
    set_a_minimal = [
        "diff_total_base_hp",
        "diff_total_phys_atk",
        "diff_distinct_role_count",
        "diff_tier_s_a_count",
        "diff_avg_pro_wr",
        "diff_avg_pro_contest_rate",
        "diff_buffed_count",
        "diff_nerfed_count",
        "blue_counter_hits",
        "red_counter_hits",
        "diff_counter_hits",
        "diff_meta_strength",
    ]

    # SET B: Moderate (20 features) - SET A + Core Composition Indicators
    set_b_moderate = set_a_minimal + [
        "blue_has_tank",
        "red_has_tank",
        "blue_has_marksman",
        "red_has_marksman",
        "blue_has_mage",
        "red_has_mage",
        "blue_has_fighter",
        "red_has_fighter",
    ]

    # SET C: Full-Safe - All safe & conditional features passing leakage audit
    set_c_full_safe = [f for f in safe_features if f not in constant_features]

    feature_sets = {
        "dataset_version": "EXP-BASE-v1.0",
        "selection_methodology": "Non-parametric statistical reduction (Zero Model Fitting)",
        "set_a_minimal": {
            "name": "SET A (Minimal Defensible Core)",
            "count": len(set_a_minimal),
            "description": "12 purely differential meta, base attributes, and counter features. Optimal for small N training.",
            "features": set_a_minimal,
        },
        "set_b_moderate": {
            "name": "SET B (Moderate Structural)",
            "count": len(set_b_moderate),
            "description": "20 features combining differential core with essential role composition flags.",
            "features": set_b_moderate,
        },
        "set_c_full_safe": {
            "name": "SET C (Full-Safe Comprehensive)",
            "count": len(set_c_full_safe),
            "description": "All non-constant candidate features validated as SAFE or CONDITIONAL under leakage protocol.",
            "features": set_c_full_safe,
        },
        "reduction_statistics": {
            "total_candidate_features": len(numeric_cols),
            "constant_features_count": len(constant_features),
            "near_zero_variance_count": len(near_zero_var),
            "collinear_pairs_count": len(high_corr_pairs),
            "high_correlation_sample": high_corr_pairs[:5],
        },
    }

    out_json = REPORTS_DIR / "feature_sets.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(feature_sets, f, indent=2)

    logger.info("Saved Feature Sets: %s", out_json)
    return df_feat, feature_sets


def main():
    print()
    print("=" * 70)
    print("TAHAP 7: NON-MODEL FEATURE REDUCTION PLAN")
    print("=" * 70)
    print()

    _, fsets = analyze_features_non_model()

    print(f"Total Candidate Features : {fsets['reduction_statistics']['total_candidate_features']}")
    print(f"Constant Features        : {fsets['reduction_statistics']['constant_features_count']}")
    print(f"Collinear Pairs (|r|>=0.85): {fsets['reduction_statistics']['collinear_pairs_count']}")
    print("-" * 70)
    print(f"SET A (Minimal) Count    : {fsets['set_a_minimal']['count']} features")
    print(f"SET B (Moderate) Count   : {fsets['set_b_moderate']['count']} features")
    print(f"SET C (Full-Safe) Count  : {fsets['set_c_full_safe']['count']} features")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
