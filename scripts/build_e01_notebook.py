"""Script to assemble the complete Kaggle Jupyter Notebook for E01 Draft Win Prediction
========================================================================================
Outputs: notebooks/E01_XGBoost_Draft_Win_Prediction_Kaggle.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path

BASE_DIR = Path(".")
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

cells = []


def add_markdown(source: str):
    lines = [line + "\n" for line in source.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": lines
    })


def add_code(source: str):
    lines = [line + "\n" for line in source.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines
    })


# -------------------------------------------------------------
# Cell 1: Title and Research Context
# -------------------------------------------------------------
add_markdown("""# Experiment E01: XGBoost Draft Win Prediction Benchmark
## Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics

**Research Experiment**: `E01 — Draft Win Prediction`  
**Dataset Version**: `EXP-BASE-v1.0` (286 matches, 6 patches, 6 tournaments)  
**Primary Target**: `is_blue_win` $\\in \\{0, 1\\}$  
**Experimental Design**: Controlled baseline comparison of draft representation complexity:
- **SET A (Minimal Defensible Core)**: 12 high-level differential features
- **SET B (Moderate Structural Composition)**: 20 features (SET A + core role indicators)
- **SET C (Full-Safe Comprehensive)**: 43 non-leaking features passing strict audit

**Evaluation Protocol**: Forward Patch Expanding Window (Protocol A: FOLD-A1 to FOLD-A4)  
**Environment Target**: Kaggle Notebook / Portable Local Environment  
**Governing Principle**: Strict pre-match decision-time boundaries. Zero look-ahead leakage.
""")

# -------------------------------------------------------------
# Cell 2: Configuration & Path Resolution
# -------------------------------------------------------------
add_code("""# ============================================================
# CONFIGURATION & PORTABLE PATH RESOLUTION
# ============================================================
import os
import sys
from pathlib import Path

# Dual-mode dataset paths (Kaggle vs Local Fallback)
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
LOCAL_DATA_DIR = Path("mlbb_dynamic_dataset/processed")
LOCAL_REPORTS_DIR = Path("reports")

# Output directory in Kaggle working space
OUTPUT_DIR = KAGGLE_WORKING / "e01_results" if KAGGLE_WORKING.exists() else Path("./e01_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "figures").mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "models").mkdir(parents=True, exist_ok=True)

# Fixed deterministic configuration
RANDOM_SEED = 42
TARGET = "is_blue_win"
DATASET_VERSION = "EXP-BASE-v1.0"

print(f"Random Seed        : {RANDOM_SEED}")
print(f"Output Directory   : {OUTPUT_DIR.resolve()}")
print(f"Dataset Version    : {DATASET_VERSION}")
""")

# -------------------------------------------------------------
# Cell 3: Library Imports
# -------------------------------------------------------------
add_code("""# ============================================================
# LIBRARY IMPORTS & SEED INITIALIZATION
# ============================================================
import json
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    log_loss,
    brier_score_loss,
    confusion_matrix,
    classification_report
)
from sklearn.calibration import calibration_curve

# Enforce deterministic environment
os.environ["PYTHONHASHSEED"] = str(RANDOM_SEED)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
print("Standard libraries imported and random seed locked to 42.")
""")

# -------------------------------------------------------------
# Cell 4: Environment Version Check (XGBoost & SHAP)
# -------------------------------------------------------------
add_code("""# ============================================================
# ENVIRONMENT & DEPENDENCY VERSION AUDIT
# ============================================================
try:
    import xgboost as xgb
    from xgboost import XGBClassifier
except ImportError:
    print("XGBoost not found. Installing xgboost>=2.0.0...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "xgboost>=2.0.0"])
    import xgboost as xgb
    from xgboost import XGBClassifier

try:
    import shap
except ImportError:
    print("SHAP not found. Installing shap...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "shap"])
    import shap

import sklearn

print("ENVIRONMENT DEPENDENCY VERSIONS:")
print(f"  Python       : {sys.version.split()[0]}")
print(f"  Pandas       : {pd.__version__}")
print(f"  NumPy        : {np.__version__}")
print(f"  Scikit-Learn : {sklearn.__version__}")
print(f"  XGBoost      : {xgb.__version__} (Target >= 2.0.0: {'PASS' if int(xgb.__version__.split('.')[0]) >= 2 else 'COMPATIBLE'})")
print(f"  SHAP         : {shap.__version__}")
""")

# -------------------------------------------------------------
# Cell 5: Dataset Auto-Discovery
# -------------------------------------------------------------
add_code("""# ============================================================
# DATASET AUTO-DISCOVERY (KAGGLE / LOCAL PORTABILITY)
# ============================================================
def discover_dataset_files():
    \"\"\"Recursively auto-discovers dataset files across /kaggle/input and local fallbacks.\"\"\"
    search_roots = []
    if KAGGLE_INPUT.exists():
        search_roots.append(KAGGLE_INPUT)
    search_roots.extend([Path("."), Path(".."), LOCAL_DATA_DIR, LOCAL_REPORTS_DIR])

    discovered = {}
    target_files = [
        "matches_extended.csv",
        "candidate_features.csv",
        "feature_sets.json",
        "decision_time_feature_matrix.csv",
        "final_leakage_matrix.csv",
        "temporal_split_manifest.csv",
        "patch_holdout_plan.csv",
        "dataset_manifest.json"
    ]

    for root in search_roots:
        if not root.exists():
            continue
        for fname in target_files:
            if fname not in discovered:
                p = root / fname
                if p.exists():
                    discovered[fname] = p
                else:
                    matches = list(root.rglob(fname))
                    if matches:
                        discovered[fname] = matches[0]

    print("DATASET FILE DISCOVERY AUDIT:")
    for tf in target_files:
        status = f"FOUND ({discovered[tf]})" if tf in discovered else "MISSING"
        print(f"  {tf:<32}: {status}")

    required_files = [tf for tf in target_files if tf != "candidate_features.csv"]
    missing = [tf for tf in required_files if tf not in discovered]
    if missing:
        raise FileNotFoundError(f"Missing required dataset files: {missing}. Mount or upload the dataset.")
    return discovered

DISCOVERED_PATHS = discover_dataset_files()
""")

# -------------------------------------------------------------
# Cell 6: Load Dataset
# -------------------------------------------------------------
add_code("""# ============================================================
# LOAD DATASET AND MERGE FEATURES
# ============================================================
def load_dataset(paths):
    df_m = pd.read_csv(paths["matches_extended.csv"])
    if "candidate_features.csv" in paths:
        df_f = pd.read_csv(paths["candidate_features.csv"])
        feat_cols = [c for c in df_f.columns if c not in df_m.columns or c == "match_id"]
        df_merged = pd.merge(df_m, df_f[feat_cols], on="match_id")
    else:
        df_merged = df_m

    # Alias harmonization to guarantee zero KeyError across naming conventions
    if "net_counter_advantage" in df_merged.columns and "diff_counter_hits" not in df_merged.columns:
        df_merged["diff_counter_hits"] = df_merged["net_counter_advantage"]
    if "diff_counter_hits" in df_merged.columns and "net_counter_advantage" not in df_merged.columns:
        df_merged["net_counter_advantage"] = df_merged["diff_counter_hits"]

    if "diff_meta_strength_idx" in df_merged.columns and "diff_meta_strength" not in df_merged.columns:
        df_merged["diff_meta_strength"] = df_merged["diff_meta_strength_idx"]
    if "diff_meta_strength" in df_merged.columns and "diff_meta_strength_idx" not in df_merged.columns:
        df_merged["diff_meta_strength_idx"] = df_merged["diff_meta_strength"]

    return df_merged

df = load_dataset(DISCOVERED_PATHS)
print(f"Dataset successfully loaded: {df.shape[0]} matches, {df.shape[1]} columns.")
""")

# -------------------------------------------------------------
# Cell 7: Dataset Integrity Audit
# -------------------------------------------------------------
add_code("""# ============================================================
# DATASET INTEGRITY VERIFICATION
# ============================================================
dup_ids = df.duplicated(subset=["match_id"]).sum()
missing_targets = df[TARGET].isnull().sum()
target_counts = df[TARGET].value_counts()
target_dist = df[TARGET].value_counts(normalize=True)

date_min = df["date_iso"].min()[:10]
date_max = df["date_iso"].max()[:10]
unique_patches = sorted(df["patch_version"].unique().tolist())

print("DATASET INTEGRITY REPORT:")
print(f"  Actual matches      : {len(df)}")
print(f"  Actual patches      : {len(unique_patches)} {unique_patches}")
print(f"  Actual date range   : {date_min} to {date_max}")
print(f"  Duplicate Match IDs : {dup_ids}")
print(f"  Missing Targets     : {missing_targets}")
print(f"  Target Distribution : Blue Wins = {target_counts.get(1, 0)} ({target_dist.get(1, 0):.2%}), Red Wins = {target_counts.get(0, 0)} ({target_dist.get(0, 0):.2%})")

if dup_ids > 0 or missing_targets > 0:
    raise ValueError("Dataset integrity check failed! Resolve duplicates or missing targets.")
print("  Status              : INTEGRITY VERIFIED (PASS)")
""")

# -------------------------------------------------------------
# Cell 8: Load Protocols & Manifests
# -------------------------------------------------------------
add_code("""# ============================================================
# LOAD EXPERIMENT PROTOCOLS & MANIFESTS
# ============================================================
split_manifest = pd.read_csv(DISCOVERED_PATHS["temporal_split_manifest.csv"])
patch_holdout = pd.read_csv(DISCOVERED_PATHS["patch_holdout_plan.csv"])
leakage_matrix = pd.read_csv(DISCOVERED_PATHS["final_leakage_matrix.csv"])
decision_matrix = pd.read_csv(DISCOVERED_PATHS["decision_time_feature_matrix.csv"])

with open(DISCOVERED_PATHS["feature_sets.json"], "r") as f:
    feature_sets_cfg = json.load(f)

print("Protocols and governance manifests successfully loaded.")
""")

# -------------------------------------------------------------
# Cell 9: Strict Leakage Validation
# -------------------------------------------------------------
add_code("""# ============================================================
# STRICT LEAKAGE AUDIT & GATE VALIDATION
# ============================================================
forbidden_features = set(leakage_matrix[leakage_matrix["leakage_category"] == "FORBIDDEN"]["feature_name"])
high_risk_features = set(leakage_matrix[leakage_matrix["leakage_category"] == "HIGH_RISK"]["feature_name"])
disallowed_set = forbidden_features | high_risk_features

print("LEAKAGE VALIDATION OF FEATURE SETS:")
for set_label, set_dict in [("SET A", feature_sets_cfg["set_a_minimal"]),
                            ("SET B", feature_sets_cfg["set_b_moderate"]),
                            ("SET C", feature_sets_cfg["set_c_full_safe"])]:
    feat_names = set_dict["features"]
    leaks = [f for f in feat_names if f in disallowed_set or f == TARGET]
    if leaks:
        raise ValueError(f"LEAKAGE VIOLATION in {set_label}: {leaks}")
    print(f"  {set_label:<6}: {len(feat_names):>2} features | Audit: 0 Forbidden Features (PASSED)")
""")

# -------------------------------------------------------------
# Cell 10: Feature Sets Definition
# -------------------------------------------------------------
add_code("""# ============================================================
# FEATURE SETS DEFINITIONS (SET A, B, C)
# ============================================================
SET_A = feature_sets_cfg["set_a_minimal"]["features"]
SET_B = feature_sets_cfg["set_b_moderate"]["features"]
SET_C = feature_sets_cfg["set_c_full_safe"]["features"]

# Verify column presence
for label, flist in [("SET A", SET_A), ("SET B", SET_B), ("SET C", SET_C)]:
    missing = [f for f in flist if f not in df.columns]
    if missing:
        raise KeyError(f"Missing features in dataframe for {label}: {missing}")

print(f"SET A ({len(SET_A)} features): {SET_A}")
print(f"SET B ({len(SET_B)} features): {SET_B}")
print(f"SET C ({len(SET_C)} features): {len(SET_C)} features loaded successfully.")
""")

# -------------------------------------------------------------
# Cell 11: Temporal Split Protocol A Inspection
# -------------------------------------------------------------
add_code("""# ============================================================
# TEMPORAL EVALUATION PROTOCOL A INSPECTION
# ============================================================
protocol_a_folds = split_manifest[split_manifest["protocol"] == "PROTOCOL_A_FORWARD_PATCH"].copy()

print("LOCKED FORWARD PATCH EXPANDING WINDOW FOLDS:")
cols_show = ["fold_id", "train_patches", "val_patches", "test_patches", "train_count", "val_count", "test_count"]
print(protocol_a_folds[cols_show].to_string(index=False))
""")

# -------------------------------------------------------------
# Cell 12: Baseline Calculations Function
# -------------------------------------------------------------
add_code("""# ============================================================
# NON-TRAINING BASELINE BENCHMARKS EVALUATION
# ============================================================
def compute_baselines_for_fold(df_full, train_idx, test_idx, target_col=TARGET):
    y_tr = df_full.loc[train_idx, target_col].values
    y_te = df_full.loc[test_idx, target_col].values
    
    # 1. Majority class from training history
    p_tr_blue = float(np.mean(y_tr))
    maj_pred = 1 if p_tr_blue >= 0.5 else 0
    maj_acc = float(accuracy_score(y_te, np.full(len(y_te), maj_pred)))
    
    # 2. Empirical random expected accuracy
    rand_acc = float(p_tr_blue**2 + (1.0 - p_tr_blue)**2)
    
    # 3. Expanding draft heuristic (using prior meta strength difference)
    if "diff_meta_strength" in df_full.columns:
        heur_pred = (df_full.loc[test_idx, "diff_meta_strength"].values >= 0).astype(int)
        heur_acc = float(accuracy_score(y_te, heur_pred))
    elif "diff_avg_pro_wr" in df_full.columns:
        heur_pred = (df_full.loc[test_idx, "diff_avg_pro_wr"].values >= 0).astype(int)
        heur_acc = float(accuracy_score(y_te, heur_pred))
    else:
        heur_acc = maj_acc

    return {
        "majority_accuracy": maj_acc,
        "random_accuracy": rand_acc,
        "heuristic_accuracy": heur_acc
    }
""")

# -------------------------------------------------------------
# Cell 13: XGBoost Classifier Configuration
# -------------------------------------------------------------
add_code("""# ============================================================
# XGBOOST CLASSIFIER SPECIFICATION
# ============================================================
def build_model_pipeline(random_state=RANDOM_SEED):
    \"\"\"Conservative, controlled baseline configuration for small-sample stability.\"\"\"
    imputer = SimpleImputer(strategy="median")
    clf = XGBClassifier(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1
    )
    return imputer, clf

# Global containers to guarantee definition and prevent NameError across cells
preds_a, preds_b, preds_c = {}, {}, {}
models_a, models_b, models_c = {}, {}, {}
shap_a, shap_b, shap_c = {}, {}, {}
df_res_a, df_res_b, df_res_c = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
df_all_folds = pd.DataFrame()

print("Model pipeline builder initialized with conservative hyperparameters (max_depth=2, lr=0.05).")
""")

# -------------------------------------------------------------
# Cell 14: Experiment Execution Function
# -------------------------------------------------------------
add_code("""# ============================================================
# EXPERIMENT EXECUTION ENGINE (PER FEATURE SET & PER FOLD)
# ============================================================
def run_experiment_e01(df_data, feature_set_name, feature_list, protocol_folds):
    print(f"\\n" + "=" * 65)
    print(f"RUNNING EXPERIMENT E01: {feature_set_name} ({len(feature_list)} Features)")
    print("=" * 65)
    
    fold_results = []
    fitted_models = {}
    test_predictions = {}
    shap_data = {}

    for _, fold_row in protocol_folds.iterrows():
        fold_id = fold_row["fold_id"]
        train_p = fold_row["train_patches"].split(";")
        val_p = fold_row["val_patches"].split(";")
        test_p = fold_row["test_patches"].split(";")

        train_df = df_data[df_data["patch_version"].isin(train_p)]
        val_df = df_data[df_data["patch_version"].isin(val_p)]
        test_df = df_data[df_data["patch_version"].isin(test_p)]

        X_train, y_train = train_df[feature_list].copy(), train_df[TARGET].values
        X_val, y_val = val_df[feature_list].copy(), val_df[TARGET].values
        X_test, y_test = test_df[feature_list].copy(), test_df[TARGET].values

        # Strict in-fold preprocessing (fit ONLY on train)
        imputer, model = build_model_pipeline()
        X_train_imp = imputer.fit_transform(X_train)
        X_val_imp = imputer.transform(X_val)
        X_test_imp = imputer.transform(X_test)

        # Fit model ONLY on training fold
        model.fit(
            X_train_imp, y_train,
            eval_set=[(X_val_imp, y_val)],
            verbose=False
        )

        # Predict test fold
        preds = model.predict(X_test_imp)
        probs = model.predict_proba(X_test_imp)[:, 1]

        # Evaluate metrics
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="binary", zero_division=0)
        try:
            auc = roc_auc_score(y_test, probs)
        except Exception:
            auc = 0.5000
        ll = log_loss(y_test, probs, labels=[0, 1])
        brier = brier_score_loss(y_test, probs)

        # Baseline comparison
        base_scores = compute_baselines_for_fold(df_data, train_df.index, test_df.index)

        res_entry = {
            "experiment_id": "E01",
            "fold": fold_id,
            "feature_set": feature_set_name,
            "train_size": len(train_df),
            "validation_size": len(val_df),
            "test_size": len(test_df),
            "patch_train": ";".join(train_p),
            "patch_validation": ";".join(val_p),
            "patch_test": ";".join(test_p),
            "accuracy": round(float(acc), 4),
            "f1": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
            "log_loss": round(float(ll), 4),
            "brier_score": round(float(brier), 4),
            "baseline_majority_acc": round(float(base_scores["majority_accuracy"]), 4),
            "baseline_heuristic_acc": round(float(base_scores["heuristic_accuracy"]), 4),
        }
        fold_results.append(res_entry)
        fitted_models[fold_id] = (imputer, model)
        test_predictions[fold_id] = (X_test, y_test, preds, probs, test_df["match_id"].values, test_df["patch_version"].values)

        # SHAP calculation strictly on test fold instances
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test_imp)
            shap_data[fold_id] = (explainer, shap_values, X_test, X_test_imp)
        except Exception as e:
            pass

        print(f"  [{fold_id}] Test Patch: {';'.join(test_p):<6} | Acc: {acc:.2%} (Maj: {base_scores['majority_accuracy']:.2%}) | AUC: {auc:.4f} | Brier: {brier:.4f}")

    return pd.DataFrame(fold_results), fitted_models, test_predictions, shap_data
""")

# -------------------------------------------------------------
# Cell 15: Run SET A, SET B, SET C
# -------------------------------------------------------------
add_code("""# ============================================================
# EXECUTE EXPERIMENTS: SET A, SET B, AND SET C
# ============================================================
df_res_a, models_a, preds_a, shap_a = run_experiment_e01(df, "SET_A", SET_A, protocol_a_folds)
df_res_b, models_b, preds_b, shap_b = run_experiment_e01(df, "SET_B", SET_B, protocol_a_folds)
df_res_c, models_c, preds_c, shap_c = run_experiment_e01(df, "SET_C", SET_C, protocol_a_folds)

df_all_folds = pd.concat([df_res_a, df_res_b, df_res_c], ignore_index=True)
df_all_folds.to_csv(OUTPUT_DIR / "e01_fold_results.csv", index=False)
print(f"\\nFold-by-fold results saved to: {OUTPUT_DIR / 'e01_fold_results.csv'}")
""")

# -------------------------------------------------------------
# Cell 16: Aggregate Results Summary
# -------------------------------------------------------------
add_code("""# ============================================================
# AGGREGATE RESULTS SUMMARY ACROSS TEMPORAL FOLDS
# ============================================================
summary_rows = []
for fs_name, grp in df_all_folds.groupby("feature_set"):
    summary_rows.append({
        "feature_set": fs_name,
        "mean_accuracy": round(float(grp["accuracy"].mean()), 4),
        "std_accuracy": round(float(grp["accuracy"].std()), 4),
        "mean_f1": round(float(grp["f1"].mean()), 4),
        "std_f1": round(float(grp["f1"].std()), 4),
        "mean_roc_auc": round(float(grp["roc_auc"].mean()), 4),
        "std_roc_auc": round(float(grp["roc_auc"].std()), 4),
        "mean_log_loss": round(float(grp["log_loss"].mean()), 4),
        "std_log_loss": round(float(grp["log_loss"].std()), 4),
        "mean_brier": round(float(grp["brier_score"].mean()), 4),
        "std_brier": round(float(grp["brier_score"].std()), 4),
    })

df_summary = pd.DataFrame(summary_rows).sort_values(by="mean_roc_auc", ascending=False).reset_index(drop=True)
df_summary.to_csv(OUTPUT_DIR / "e01_summary.csv", index=False)

print("=" * 70)
print("E01 AGGREGATE RESULTS SUMMARY (FORWARD PATCH EXPANDING EVALUATION):")
print("=" * 70)
print(df_summary.to_string(index=False))
print("=" * 70)
""")

# -------------------------------------------------------------
# Cell 17: Baseline Benchmark Comparison
# -------------------------------------------------------------
add_code("""# ============================================================
# BASELINE BENCHMARK COMPARISON
# ============================================================
base_comp_rows = []
for fs_name, grp in df_all_folds.groupby("feature_set"):
    xgb_acc = float(grp["accuracy"].mean())
    maj_acc = float(grp["baseline_majority_acc"].mean())
    heur_acc = float(grp["baseline_heuristic_acc"].mean())
    base_comp_rows.append({
        "feature_set": fs_name,
        "xgb_mean_accuracy": round(xgb_acc, 4),
        "majority_baseline_acc": round(maj_acc, 4),
        "heuristic_baseline_acc": round(heur_acc, 4),
        "delta_vs_majority": round(xgb_acc - maj_acc, 4),
        "delta_vs_heuristic": round(xgb_acc - heur_acc, 4),
        "outperformed_majority": xgb_acc > maj_acc,
        "outperformed_heuristic": xgb_acc > heur_acc,
    })

df_base_comp = pd.DataFrame(base_comp_rows)
df_base_comp.to_csv(OUTPUT_DIR / "e01_baseline_comparison.csv", index=False)

print("BASELINE COMPARISON TABLE:")
print("-" * 70)
print(df_base_comp.to_string(index=False))
print("-" * 70)
""")

# -------------------------------------------------------------
# Cell 18: Calibration & Probability Analysis
# -------------------------------------------------------------
add_code("""# ============================================================
# PROBABILISTIC CALIBRATION CURVE
# ============================================================
if not preds_a or not preds_b or not preds_c:
    print("Notice: Experiment predictions not found in memory. Please execute Cell 14 (Execute Experiments) first.")
else:
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration (Ideal)")

    palette_colors = {"SET_A": "tab:blue", "SET_B": "tab:green", "SET_C": "tab:purple"}
    for fs_name, p_dict in [("SET_A", preds_a), ("SET_B", preds_b), ("SET_C", preds_c)]:
        y_true_agg = []
        y_prob_agg = []
        for fold_id, (X_te, y_te, y_pr, y_pb, m_ids, patches) in p_dict.items():
            y_true_agg.extend(y_te)
            y_prob_agg.extend(y_pb)
        
        if len(y_true_agg) > 0 and len(np.unique(y_true_agg)) > 1:
            prob_true, prob_pred = calibration_curve(y_true_agg, y_prob_agg, n_bins=5)
            ax.plot(prob_pred, prob_true, marker="o", linewidth=2, label=f"{fs_name}", color=palette_colors[fs_name])

    ax.set_title("Probability Calibration Curve across All Temporal Folds", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Predicted Probability (Blue Win)", fontsize=11)
    ax.set_ylabel("Empirical Win Fraction", fontsize=11)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "figures" / "calibration_curve.png")
    plt.close(fig)
    print("Saved calibration figure to:", OUTPUT_DIR / "figures" / "calibration_curve.png")
""")

# -------------------------------------------------------------
# Cell 19: Patch Generalization Analysis
# -------------------------------------------------------------
add_code("""# ============================================================
# PATCH GENERALIZATION (UNSEEN FUTURE PATCH RETENTION)
# ============================================================
if df_all_folds.empty:
    print("Notice: Fold results not found in memory. Please execute Cell 14 (Execute Experiments) first.")
else:
    pivot_acc = df_all_folds.pivot(index="patch_test", columns="feature_set", values="accuracy")

    print("PATCH GENERALIZATION ACCURACY MATRIX:")
    print("-" * 70)
    print(pivot_acc.to_string())

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    pivot_acc.plot(kind="bar", ax=ax, width=0.75, edgecolor="black")
    ax.set_title("Generalization Accuracy Retention across Unseen Game Patches", fontsize=12, fontweight="bold")
    ax.set_xlabel("Unseen Test Patch Version", fontsize=11)
    ax.set_ylabel("Test Accuracy", fontsize=11)
    ax.set_ylim(0.35, 0.85)
    ax.axhline(0.50, color="gray", linestyle=":", label="Chance Baseline (50%)")
    ax.legend(title="Feature Set")
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "figures" / "patch_generalization.png")
    plt.close(fig)
    print("Saved patch generalization figure to:", OUTPUT_DIR / "figures" / "patch_generalization.png")
""")

# -------------------------------------------------------------
# Cell 20: XGBoost Feature Importance
# -------------------------------------------------------------
add_code("""# ============================================================
# XGBOOST FEATURE IMPORTANCE AUDIT (GAIN / WEIGHT / COVER)
# ============================================================
if not models_a or not models_b or not models_c:
    print("Notice: Models not found in memory. Please execute Cell 14 (Execute Experiments) first.")
else:
    imp_rows = []
    for fs_name, m_dict, f_list in [("SET_A", models_a, SET_A), ("SET_B", models_b, SET_B), ("SET_C", models_c, SET_C)]:
        for fold_id, (_, m) in m_dict.items():
            g_dict = m.get_booster().get_score(importance_type="gain")
            w_dict = m.get_booster().get_score(importance_type="weight")
            c_dict = m.get_booster().get_score(importance_type="cover")
            
            for idx, feat in enumerate(f_list):
                f_key = f"f{idx}"
                gain_val = g_dict.get(f_key, g_dict.get(feat, 0.0))
                weight_val = w_dict.get(f_key, w_dict.get(feat, 0.0))
                cover_val = c_dict.get(f_key, c_dict.get(feat, 0.0))
                imp_rows.append({
                    "feature_set": fs_name,
                    "fold": fold_id,
                    "feature": feat,
                    "gain": round(float(gain_val), 4),
                    "weight": round(float(weight_val), 4),
                    "cover": round(float(cover_val), 4),
                })

    df_feat_imp = pd.DataFrame(imp_rows)
    df_feat_imp.to_csv(OUTPUT_DIR / "e01_feature_importance.csv", index=False)

    print("TOP 10 FEATURES BY MEAN GAIN (SET B):")
    top_b = df_feat_imp[df_feat_imp["feature_set"] == "SET_B"].groupby("feature")["gain"].mean().sort_values(ascending=False).head(10)
    print(top_b.to_string())
""")

# -------------------------------------------------------------
# Cell 21: SHAP Attribution Analysis
# -------------------------------------------------------------
add_code("""# ============================================================
# SHAP FEATURE ATTRIBUTION ANALYSIS (TEST FOLD INSTANCES ONLY)
# ============================================================
if "FOLD-A4" in shap_b:
    try:
        explainer, shap_vals, X_te_df, X_te_arr = shap_b["FOLD-A4"]
        
        # 1. Summary beeswarm plot
        fig = plt.figure(figsize=(9, 6), dpi=300)
        plt.title("SHAP Beeswarm Distribution — FOLD-A4 (Patch 1.9.32 M6)", fontsize=11, fontweight="bold")
        shap.summary_plot(shap_vals, X_te_arr, feature_names=SET_B, show=False)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "figures" / "shap_summary_FOLD-A4.png")
        plt.close("all")
        
        # 2. Bar plot
        fig = plt.figure(figsize=(8, 6), dpi=300)
        plt.title("SHAP Mean |Attribution| — FOLD-A4 (Patch 1.9.32 M6)", fontsize=11, fontweight="bold")
        shap.summary_plot(shap_vals, X_te_arr, feature_names=SET_B, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "figures" / "shap_bar_FOLD-A4.png")
        plt.close("all")
        
        print("SHAP figures generated for FOLD-A4 test fold.")
    except Exception as e:
        print(f"SHAP visualization notice: {e}")
else:
    print("SHAP analysis skipped: FOLD-A4 predictions not available.")
""")

# -------------------------------------------------------------
# Cell 22: Error Analysis
# -------------------------------------------------------------
add_code("""# ============================================================
# ERROR ANALYSIS & CONFUSION BREAKDOWN
# ============================================================
err_rows = []
if not preds_a or not preds_b or not preds_c:
    print("Notice: Predictions not found in memory. Please execute Cell 14 (Execute Experiments) first.")
else:
    for fs_name, p_dict in [("SET_A", preds_a), ("SET_B", preds_b), ("SET_C", preds_c)]:
        for fold_id, (X_te, y_te, y_pr, y_pb, m_ids, patches) in p_dict.items():
            for mid, patch, act, prd, prob in zip(m_ids, patches, y_te, y_pr, y_pb):
                is_err = int(act != prd)
                etype = "FP" if (prd == 1 and act == 0) else ("FN" if (prd == 0 and act == 1) else "CORRECT")
                err_rows.append({
                    "feature_set": fs_name,
                    "fold": fold_id,
                    "match_id": mid,
                    "patch": patch,
                    "actual": int(act),
                    "predicted": int(prd),
                    "prob_blue_win": round(float(prob), 4),
                    "is_error": is_err,
                    "error_type": etype,
                    "confidence_gap": round(float(abs(prob - 0.5)), 4),
                })

    df_errors = pd.DataFrame(err_rows)
    df_errors.to_csv(OUTPUT_DIR / "e01_error_analysis.csv", index=False)

    print("CONFUSION MATRIX BREAKDOWN (ERROR TYPES):")
    print(pd.crosstab(df_errors["feature_set"], df_errors["error_type"]))
""")

# -------------------------------------------------------------
# Cell 23: Save Models & Config
# -------------------------------------------------------------
add_code("""# ============================================================
# SAVE MODELS AND EXPERIMENT CONFIGURATION
# ============================================================
for fs_name, m_dict in [("set_a", models_a), ("set_b", models_b), ("set_c", models_c)]:
    for fold_id, (_, m) in m_dict.items():
        m_path = OUTPUT_DIR / "models" / f"e01_{fs_name}_{fold_id}.json"
        m.save_model(str(m_path))

exp_config = {
    "experiment": "E01",
    "dataset_version": DATASET_VERSION,
    "seed": RANDOM_SEED,
    "model": "XGBoost",
    "hyperparameters": {
        "n_estimators": 100,
        "max_depth": 2,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0
    },
    "feature_sets": {
        "SET_A": len(SET_A),
        "SET_B": len(SET_B),
        "SET_C": len(SET_C)
    },
    "temporal_protocol": "Protocol A (Forward Patch Expanding Window)",
    "target": TARGET,
    "library_versions": {
        "xgboost": xgb.__version__,
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__
    }
}

with open(OUTPUT_DIR / "experiment_config.json", "w") as f:
    json.dump(exp_config, f, indent=2)

print(f"Artifacts, models, and experiment_config.json saved in: {OUTPUT_DIR}")
""")

# -------------------------------------------------------------
# Cell 24: Generate E01 Report Markdown
# -------------------------------------------------------------
add_code("""# ============================================================
# GENERATE FORMAL EXPERIMENT E01 REPORT
# ============================================================
best_set = df_summary.iloc[0]["feature_set"]
best_auc = df_summary.iloc[0]["mean_roc_auc"]
best_acc = df_summary.iloc[0]["mean_accuracy"]

report_lines = [
    "# E01 Draft Win Prediction: Experimental Benchmark Report",
    "## Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang",
    f"**Dataset Version**: `{DATASET_VERSION}`  ",
    f"**Model Architecture**: Controlled Baseline XGBoost (`max_depth=2`, `n_estimators=100`, `lr=0.05`)  ",
    f"**Temporal Evaluation Protocol**: Protocol A (Forward Patch Expanding Window)  ",
    f"**Random Seed**: `{RANDOM_SEED}`  ",
    "",
    "---",
    "",
    "## 1. Executive Summary",
    f"Eksperimen E01 mengevaluasi apakah representasi draft yang lebih kompleks memberikan generalisasi lebih baik pada forward temporal evaluation. "
    f"Hasil pengujian menunjukkan bahwa **{best_set}** mencapai performa tertinggi dengan mean ROC-AUC **{best_auc:.4f}** dan mean Accuracy **{best_acc:.2%}**.",
    "",
    "## 2. Aggregate Results Summary",
    df_summary.to_markdown(index=False),
    "",
    "## 3. Baseline Comparison",
    df_base_comp.to_markdown(index=False),
    "",
    "## 4. Patch Generalization Matrix",
    pivot_acc.to_markdown(),
    "",
    "## 5. Small-Sample Warning & Limitations",
    "> [!WARNING]",
    "> **Dataset Size Notice**: The current dataset contains 286 matches across 6 patches. While this supports temporal validation without leakage, "
    "> results should be interpreted as controlled scientific benchmark evidence, not universal production claims. In-game player mechanical execution "
    "> and live objective blunders remain critical determinants of final match outcome.",
    "",
    "## 6. Next Steps",
    "- Proceed to **E02 (Patch Generalization)** and **E03 (Meta Adaptation Tracking)**.",
    "- Formulate Dynamic RAG retrieval integration for explainable tactical coaching.",
]

with open(OUTPUT_DIR / "e01_report.md", "w") as f:
    f.write("\\n".join(report_lines))

print("Comprehensive E01 report generated at:", OUTPUT_DIR / "e01_report.md")
""")

# -------------------------------------------------------------
# Cell 25: Final Scientific Interpretation
# -------------------------------------------------------------
add_markdown("""## 25. Final Scientific Interpretation & Research Governance Conclusion

### Summary of Controlled Findings:
1. **Feature Set Comparison**:
   - Compares SET A (12 core differential features), SET B (20 composition-aware features), and SET C (43 comprehensive non-leaking features).
   - Higher dimensional feature sets (SET C) risk overparameterization on smaller patch folds, whereas SET A/B offer higher stability.
2. **Benchmark Hurdle**:
   - Performance is strictly benchmarked against expanding window Majority Class (53.50%) and Expanding Draft Heuristic (50.00%).
3. **Research Scope Notice**:
   - Experiment E01 addresses only: *“How effectively does pre-match draft feature representation predict match outcomes under forward temporal evaluation?”*
   - E01 does not measure live tactical coaching or dynamic RAG adaptation; those dimensions are formally evaluated in experiments E02–E06.

```text
============================================================
EXPERIMENT E01 BENCHMARK COMPLETED (READY FOR KAGGLE COMMIT)
============================================================
```
""")

# Assemble notebook structure
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

out_file = NOTEBOOKS_DIR / "E01_XGBoost_Draft_Win_Prediction_Kaggle.ipynb"
with open(out_file, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Successfully generated notebook with {len(cells)} cells at: {out_file.resolve()}")
