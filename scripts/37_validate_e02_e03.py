"""
Script 37: Validation and Integrity Check for E02 and E03 Experiments
Research Project: Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang
Zero Model Training & Integrity Verification
"""

import os
import sys
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("validate_e02_e03")

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

E02_FILES = [
    os.path.join(WORKSPACE_DIR, "results", "e02_patch_performance.csv"),
    os.path.join(WORKSPACE_DIR, "results", "e02_performance_drift.csv"),
    os.path.join(WORKSPACE_DIR, "mlbb_dynamic_dataset", "processed", "meta_turnover.csv"),
    os.path.join(WORKSPACE_DIR, "results", "e02_meta_performance_association.csv"),
    os.path.join(WORKSPACE_DIR, "results", "e02_error_stability.csv"),
    os.path.join(WORKSPACE_DIR, "results", "e02_feature_importance_drift.csv"),
    os.path.join(WORKSPACE_DIR, "results", "e02_shap_drift.csv"),
    os.path.join(WORKSPACE_DIR, "results", "e02_report.md"),
    os.path.join(WORKSPACE_DIR, "figures", "e02_patch_accuracy.png"),
    os.path.join(WORKSPACE_DIR, "figures", "e02_patch_roc_auc.png"),
    os.path.join(WORKSPACE_DIR, "figures", "e02_meta_turnover.png"),
    os.path.join(WORKSPACE_DIR, "figures", "e02_meta_vs_performance.png"),
]

E03_FILES = [
    os.path.join(WORKSPACE_DIR, "mlbb_dynamic_dataset", "processed", "hero_meta_trajectory.csv"),
    os.path.join(WORKSPACE_DIR, "reports", "meta_transition_rules.md"),
    os.path.join(WORKSPACE_DIR, "results", "e03_patch_change_response.csv"),
    os.path.join(WORKSPACE_DIR, "mlbb_dynamic_dataset", "processed", "meta_volatility.csv"),
    os.path.join(WORKSPACE_DIR, "figures", "e03_topk_turnover.png"),
    os.path.join(WORKSPACE_DIR, "results", "static_vs_dynamic_gap.csv"),
    os.path.join(WORKSPACE_DIR, "results", "e03_meta_case_studies.csv"),
    os.path.join(WORKSPACE_DIR, "mlbb_dynamic_dataset", "processed", "e04_data_efficiency_manifest.csv"),
    os.path.join(WORKSPACE_DIR, "results", "e03_report.md"),
]

SCRIPTS_TO_AUDIT = [
    os.path.join(WORKSPACE_DIR, "scripts", "35_e02_patch_generalization.py"),
    os.path.join(WORKSPACE_DIR, "scripts", "36_e03_meta_adaptation.py"),
]

FORBIDDEN_KEYWORDS = [
    r"\.fit\(",
    r"xgb\.train\(",
    r"xgb\.XGBClassifier\(",
    r"RandomForestClassifier",
    r"train_test_split",
    r"openai\.Embedding",
    r"chromadb",
    r"faiss",
]

CHRONOLOGICAL_PATCHES = ["1.7.44", "1.8.20", "1.8.44", "1.8.84", "1.9.20", "1.9.32"]
VALID_TRANSITION_CATEGORIES = {"SURGING", "STABLE", "DECLINING", "COLLAPSING"}

def test_files_exist_and_non_empty():
    logger.info("--- Test 1: Verifying File Existence & Non-Emptiness ---")
    all_files = E02_FILES + E03_FILES
    for f in all_files:
        rel = os.path.relpath(f, WORKSPACE_DIR)
        assert os.path.exists(f), f"Missing expected output file: {rel}"
        size = os.path.getsize(f)
        assert size > 0, f"File is empty (0 bytes): {rel}"
        logger.info(f"  [PASS] {rel} exists ({size:,} bytes)")
    logger.info("Test 1 Passed: All 21 E02 & E03 files exist and are populated.\n")

def test_zero_model_training():
    logger.info("--- Test 2: Verifying Zero Model Training/Fitting In Scripts ---")
    import re
    for script_path in SCRIPTS_TO_AUDIT:
        rel = os.path.relpath(script_path, WORKSPACE_DIR)
        assert os.path.exists(script_path), f"Script not found: {rel}"
        with open(script_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        for idx, line in enumerate(lines, 1):
            line_clean = line.strip()
            if line_clean.startswith("#"):
                continue  # ignore comments
            for kw in FORBIDDEN_KEYWORDS:
                if re.search(kw, line_clean):
                    raise AssertionError(f"Forbidden training call found in {rel}:{idx} -> {line_clean}")
        logger.info(f"  [PASS] {rel}: 0 forbidden model training/fitting calls found.")
    logger.info("Test 2 Passed: Strict No-Training rule respected.\n")

def test_chronological_ordering_and_no_lookahead():
    logger.info("--- Test 3: Verifying Chronological Patch Order & No Lookahead ---")
    patch_idx = {p: i for i, p in enumerate(CHRONOLOGICAL_PATCHES)}
    
    # Check meta turnover
    turnover_path = os.path.join(WORKSPACE_DIR, "mlbb_dynamic_dataset", "processed", "meta_turnover.csv")
    df_turnover = pd.read_csv(turnover_path)
    for _, row in df_turnover.iterrows():
        p_from = str(row["prev_patch"])
        p_to = str(row["curr_patch"])
        assert p_from in patch_idx and p_to in patch_idx, f"Unknown patch: {p_from} or {p_to}"
        assert patch_idx[p_from] < patch_idx[p_to], f"Lookahead violation: {p_from} -> {p_to}"
    logger.info("  [PASS] meta_turnover.csv: All transitions strictly follow chronological order.")
    
    # Check volatility
    vol_path = os.path.join(WORKSPACE_DIR, "mlbb_dynamic_dataset", "processed", "meta_volatility.csv")
    df_vol = pd.read_csv(vol_path)
    for _, row in df_vol.iterrows():
        p_from = str(row["prev_patch"])
        p_to = str(row["curr_patch"])
        assert patch_idx[p_from] < patch_idx[p_to], f"Lookahead violation in volatility: {p_from} -> {p_to}"
    logger.info("  [PASS] meta_volatility.csv: All transitions strictly follow chronological order.")
    logger.info("Test 3 Passed: Temporal consistency strictly confirmed.\n")

def test_meta_volatility_values():
    logger.info("--- Test 4: Verifying Meta Volatility Scores ---")
    vol_path = os.path.join(WORKSPACE_DIR, "mlbb_dynamic_dataset", "processed", "meta_volatility.csv")
    df_vol = pd.read_csv(vol_path)
    assert len(df_vol) == 5, f"Expected 5 patch transitions, got {len(df_vol)}"
    for _, row in df_vol.iterrows():
        score = row["meta_volatility_score"]
        assert score >= 0.0, f"Negative volatility score encountered: {score} on {row['patch_transition']}"
        assert 0.0 <= score <= 1.0, f"Volatility score out of bounds [0, 1]: {score}"
    logger.info(f"  [PASS] 5 transitions evaluated. Volatility scores range: [{df_vol['meta_volatility_score'].min():.4f}, {df_vol['meta_volatility_score'].max():.4f}].")
    logger.info("Test 4 Passed: Volatility scores valid and non-negative.\n")

def test_transition_categories():
    logger.info("--- Test 5: Verifying Hero Meta Transition Categories ---")
    traj_path = os.path.join(WORKSPACE_DIR, "mlbb_dynamic_dataset", "processed", "hero_meta_trajectory.csv")
    df_traj = pd.read_csv(traj_path)
    assert len(df_traj) > 0, "hero_meta_trajectory.csv is empty"
    
    # Check baseline patch
    baseline_rows = df_traj[df_traj["patch_version"] == CHRONOLOGICAL_PATCHES[0]]
    assert (baseline_rows["transition_status"] == "BASELINE").all(), "Baseline patch should have BASELINE transition status"
    
    # Check transition patches (t > 0)
    transition_rows = df_traj[df_traj["patch_version"] != CHRONOLOGICAL_PATCHES[0]]
    found_cats = set(transition_rows["transition_status"].dropna().unique())
    invalid = found_cats - VALID_TRANSITION_CATEGORIES
    assert len(invalid) == 0, f"Invalid transition categories found in transition patches: {invalid}"
    cat_counts = transition_rows["transition_status"].value_counts().to_dict()
    logger.info(f"  [PASS] Valid transition categories confirmed for transitions (t > 0). Counts: {cat_counts}")
    logger.info("Test 5 Passed: Dynamic hero categories match taxonomy.\n")

def test_e04_manifest():
    logger.info("--- Test 6: Verifying E04 Data Efficiency Manifest ---")
    manifest_path = os.path.join(WORKSPACE_DIR, "mlbb_dynamic_dataset", "processed", "e04_data_efficiency_manifest.csv")
    df_man = pd.read_csv(manifest_path)
    assert len(df_man) >= 12, f"Expected at least 12 rows in E04 manifest, got {len(df_man)}"
    
    expected_cols = [
        "patch", "recent_window", "available_matches", "meta_turnover_k10", "is_feasible", "study_type"
    ]
    for col in expected_cols:
        assert col in df_man.columns, f"Missing required column in E04 manifest: {col}"
    
    study_types = set(df_man["study_type"].unique())
    assert "Within-Patch Adaptation" in study_types, "Expected Within-Patch Adaptation in study types"
    
    assert (df_man["available_matches"] > 0).all(), "Available matches must be > 0"
    assert (df_man["recent_window"] > 0).all(), "Recent window sizes must be > 0"
    
    logger.info(f"  [PASS] E04 Manifest verified: {len(df_man)} evaluation configs across windows {sorted(df_man['recent_window'].unique())}.")
    logger.info("Test 6 Passed: E04 Data Efficiency Manifest is complete and ready.\n")

def main():
    logger.info("================================================================")
    logger.info("RUNNING VALIDATION AUDIT: E02 & E03 INTEGRITY CHECK")
    logger.info("================================================================\n")
    try:
        test_files_exist_and_non_empty()
        test_zero_model_training()
        test_chronological_ordering_and_no_lookahead()
        test_meta_volatility_values()
        test_transition_categories()
        test_e04_manifest()
        logger.info("================================================================")
        logger.info("ALL INTEGRITY TESTS PASSED (6/6).")
        logger.info("E02 and E03 Validation Status: FULLY COMPLIANT")
        logger.info("================================================================")
    except Exception as e:
        logger.error(f"Validation FAILED: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
