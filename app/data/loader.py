"""Cached Data Loaders for MLBB AI Coach Application
===================================================
"""

import json
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
import streamlit as st

from app.config import DATA_DIR, RESULTS_DIR, BASE_DIR


@st.cache_data(show_spinner=False)
def load_hero_metadata() -> pd.DataFrame:
    """Load the 126 hero metadata dataset."""
    fpath = DATA_DIR / "hero_meta.csv"
    if not fpath.exists():
        raise FileNotFoundError(f"Missing hero metadata: {fpath}")
    df = pd.read_csv(fpath)
    return df


@st.cache_data(show_spinner=False)
def get_hero_names() -> List[str]:
    """Return sorted list of valid hero names."""
    df = load_hero_metadata()
    return sorted(df["hero_name"].unique().tolist())


@st.cache_data(show_spinner=False)
def load_patch_changes() -> pd.DataFrame:
    """Load patch adjustments dataset."""
    fpath = DATA_DIR / "patch_changes.csv"
    if not fpath.exists():
        return pd.DataFrame()
    return pd.read_csv(fpath)


@st.cache_data(show_spinner=False)
def load_research_metrics() -> Dict[str, pd.DataFrame]:
    """Loads validated research benchmark tables from E01-E07."""
    metrics = {}

    # E01
    p_e01 = RESULTS_DIR / "e01_baseline_comparison.csv"
    if p_e01.exists():
        metrics["e01_baseline"] = pd.read_csv(p_e01)

    p_e01_feat = RESULTS_DIR / "e01_feature_importance.csv"
    if p_e01_feat.exists():
        metrics["e01_features"] = pd.read_csv(p_e01_feat)

    # E05 / E06
    p_e06 = RESULTS_DIR / "e06_main_results.csv"
    if p_e06.exists():
        metrics["e06_main"] = pd.read_csv(p_e06)

    # E07
    p_e07_sum = RESULTS_DIR / "e07_evaluation_system_summary.csv"
    if p_e07_sum.exists():
        metrics["e07_summary"] = pd.read_csv(p_e07_sum)

    p_e07_stat = RESULTS_DIR / "e07_wilcoxon_tests.csv"
    if p_e07_stat.exists():
        metrics["e07_wilcoxon"] = pd.read_csv(p_e07_stat)

    return metrics
