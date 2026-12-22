"""XGBoost Draft Win Prediction Engine
=====================================
Loads the pre-registered E01 XGBClassifier (SET_B, 20 features) and performs
feature extraction and inference on real-time interactive drafts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBClassifier

from app.config import XGBOOST_MODEL_FILE, XGBOOST_METADATA_FILE
from app.data.loader import load_hero_metadata, load_patch_changes
from app.data.metadata import TIER_WEIGHTS, ROLES


@st.cache_resource(show_spinner=False)
def load_xgboost_model() -> Tuple[Optional[XGBClassifier], Optional[Dict[str, Any]]]:
    """Loads the trained XGBoost model and its metadata artifact.
    Returns (None, None) if artifact is missing.
    """
    if not XGBOOST_MODEL_FILE.exists() or not XGBOOST_METADATA_FILE.exists():
        return None, None

    try:
        model = XGBClassifier()
        model.load_model(str(XGBOOST_MODEL_FILE))

        with open(XGBOOST_METADATA_FILE, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        return model, metadata
    except Exception as e:
        print(f"Error loading XGBoost model: {e}")
        return None, None


def extract_draft_features(
    blue_picks: List[str],
    red_picks: List[str],
    bans: List[str],
    target_patch: str = "1.8.44",
) -> pd.DataFrame:
    """Extracts the 20 SET_B differential features from arbitrary user drafts
    using verified historical hero statistics and patch adjustments.
    """
    df_hero = load_hero_metadata().set_index("hero_name")
    df_patches = load_patch_changes()

    # Counter lookup
    hero_counters = {}
    for hname, row in df_hero.iterrows():
        cntrs = str(row.get("top_counters", ""))
        if cntrs and cntrs != "nan":
            hero_counters[hname] = [c.split(" (")[0].strip().lower() for c in cntrs.split("; ")]
        else:
            hero_counters[hname] = []

    # Patch adjustments for target patch
    patch_df = df_patches[df_patches["patch_version"] == target_patch]
    buffed = set(patch_df[patch_df["change_type"] == "buff"]["target_name"].str.lower())
    nerfed = set(patch_df[patch_df["change_type"] == "nerf"]["target_name"].str.lower())

    b_clean = [h.strip() for h in blue_picks if h in df_hero.index]
    r_clean = [h.strip() for h in red_picks if h in df_hero.index]

    # 1. Total Base HP
    b_hp = sum(df_hero.loc[h]["base_hp"] for h in b_clean)
    r_hp = sum(df_hero.loc[h]["base_hp"] for h in r_clean)
    diff_total_base_hp = b_hp - r_hp

    # 2. Total Phys Atk
    b_atk = sum(df_hero.loc[h]["base_physical_attack"] for h in b_clean)
    r_atk = sum(df_hero.loc[h]["base_physical_attack"] for h in r_clean)
    diff_total_phys_atk = b_atk - r_atk

    # 3. Roles
    b_roles = [df_hero.loc[h]["role_primary"] for h in b_clean]
    r_roles = [df_hero.loc[h]["role_primary"] for h in r_clean]
    diff_distinct_role_count = len(set(b_roles)) - len(set(r_roles))

    # 4. Tier S & A count
    b_tiers = [df_hero.loc[h]["meta_tier_current"] for h in b_clean]
    r_tiers = [df_hero.loc[h]["meta_tier_current"] for h in r_clean]
    diff_tier_s_a_count = (b_tiers.count("S") + b_tiers.count("A")) - (r_tiers.count("S") + r_tiers.count("A"))

    # 5. Pro Win Rates & Contest Rates
    b_wrs = [df_hero.loc[h]["pro_win_rate"] for h in b_clean if pd.notnull(df_hero.loc[h]["pro_win_rate"])]
    r_wrs = [df_hero.loc[h]["pro_win_rate"] for h in r_clean if pd.notnull(df_hero.loc[h]["pro_win_rate"])]
    b_avg_wr = float(np.mean(b_wrs)) if b_wrs else 0.50
    r_avg_wr = float(np.mean(r_wrs)) if r_wrs else 0.50
    diff_avg_pro_wr = b_avg_wr - r_avg_wr

    b_crs = [df_hero.loc[h]["pro_contest_rate"] for h in b_clean if pd.notnull(df_hero.loc[h]["pro_contest_rate"])]
    r_crs = [df_hero.loc[h]["pro_contest_rate"] for h in r_clean if pd.notnull(df_hero.loc[h]["pro_contest_rate"])]
    b_avg_cr = float(np.mean(b_crs)) if b_crs else 0.20
    r_avg_cr = float(np.mean(r_crs)) if r_crs else 0.20
    diff_avg_pro_contest_rate = b_avg_cr - r_avg_cr

    # 6. Buffed & Nerfed Counts
    b_buffed = sum(1 for h in b_clean if h.lower() in buffed)
    r_buffed = sum(1 for h in r_clean if h.lower() in buffed)
    diff_buffed_count = b_buffed - r_buffed

    b_nerfed = sum(1 for h in b_clean if h.lower() in nerfed)
    r_nerfed = sum(1 for h in r_clean if h.lower() in nerfed)
    diff_nerfed_count = b_nerfed - r_nerfed

    # 7. Counter Matchup Hits
    b_cntr_hits = 0
    for bh in b_clean:
        counters_of_blue = hero_counters.get(bh, [])
        for rh in r_clean:
            if rh.lower() in counters_of_blue:
                b_cntr_hits += 1

    r_cntr_hits = 0
    for rh in r_clean:
        counters_of_red = hero_counters.get(rh, [])
        for bh in b_clean:
            if bh.lower() in counters_of_red:
                r_cntr_hits += 1

    diff_counter_hits = b_cntr_hits - r_cntr_hits

    # 8. Meta Strength
    b_strength = sum(TIER_WEIGHTS.get(t, 1.0) for t in b_tiers)
    r_strength = sum(TIER_WEIGHTS.get(t, 1.0) for t in r_tiers)
    diff_meta_strength = b_strength - r_strength

    # 9. Composition Presence
    feat_dict = {
        "diff_total_base_hp": diff_total_base_hp,
        "diff_total_phys_atk": diff_total_phys_atk,
        "diff_distinct_role_count": diff_distinct_role_count,
        "diff_tier_s_a_count": diff_tier_s_a_count,
        "diff_avg_pro_wr": diff_avg_pro_wr,
        "diff_avg_pro_contest_rate": diff_avg_pro_contest_rate,
        "diff_buffed_count": diff_buffed_count,
        "diff_nerfed_count": diff_nerfed_count,
        "blue_counter_hits": b_cntr_hits,
        "red_counter_hits": r_cntr_hits,
        "diff_counter_hits": diff_counter_hits,
        "diff_meta_strength": diff_meta_strength,
        "blue_has_tank": int("Tank" in b_roles),
        "red_has_tank": int("Tank" in r_roles),
        "blue_has_marksman": int("Marksman" in b_roles),
        "red_has_marksman": int("Marksman" in r_roles),
        "blue_has_mage": int("Mage" in b_roles),
        "red_has_mage": int("Mage" in r_roles),
        "blue_has_fighter": int("Fighter" in b_roles),
        "red_has_fighter": int("Fighter" in r_roles),
    }

    return pd.DataFrame([feat_dict])


def predict_draft_win_rate(
    blue_picks: List[str],
    red_picks: List[str],
    bans: List[str],
    target_patch: str = "1.8.44",
) -> Optional[Dict[str, Any]]:
    """Runs XGBoost inference on a given 5v5 draft.
    Returns prediction dict or None if model artifact is missing.
    """
    model, metadata = load_xgboost_model()
    if model is None or metadata is None:
        return None

    features_df = extract_draft_features(blue_picks, red_picks, bans, target_patch)
    feature_list = metadata["features"]
    X = features_df[feature_list].copy()

    # Impute medians if any missing
    medians = metadata.get("medians", {})
    for col in X.columns:
        if X[col].isnull().any():
            X[col] = X[col].fillna(medians.get(col, 0.0))

    probs = model.predict_proba(X.values)[0]
    blue_prob = float(probs[1])
    red_prob = float(probs[0])
    winner = "Blue Side" if blue_prob >= 0.5 else "Red Side"
    confidence = abs(blue_prob - 0.5) * 2.0  # Normalized confidence [0, 1]

    # Rank top contributing features
    importances = metadata.get("feature_importance", {})
    feature_contributions = []
    for feat in feature_list:
        val = float(X.iloc[0][feat])
        imp = float(importances.get(feat, 0.0))
        feature_contributions.append({
            "feature": feat,
            "value": round(val, 4),
            "importance": round(imp, 4),
        })

    feature_contributions.sort(key=lambda x: x["importance"], reverse=True)

    return {
        "blue_win_prob": blue_prob,
        "red_win_prob": red_prob,
        "predicted_winner": winner,
        "confidence": confidence,
        "top_features": feature_contributions[:6],
        "feature_row": features_df.iloc[0].to_dict(),
        "model_version": metadata.get("model_type", "XGBClassifier"),
        "dataset_version": metadata.get("dataset_version", "EXP-BASE-v1.0"),
    }
