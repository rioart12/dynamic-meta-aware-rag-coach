"""Tahap 35: Export & Package Kaggle Dataset with Physical Splits
===============================================================
Membuat paket dataset mandiri di 'kaggle_dataset/' yang siap di-upload ke Kaggle:
1. Menyalin seluruh dataset inti dan manifes protokol
2. Membuat partisi file fisik Train, Validation, dan Test di 'kaggle_dataset/splits/'
   berdasarkan Protocol A (Forward Patch) dan Protocol B (Within-Patch)
3. Menggabungkan kolom fitur kandidat sehingga setiap file split sudah self-contained
4. Mengompresi folder menjadi 'kaggle_dataset.zip' untuk drag-and-drop upload

Output:
- kaggle_dataset/ (folder lengkap)
- kaggle_dataset/splits/ (file CSV per fold)
- kaggle_dataset.zip (arsip siap upload)
"""

from __future__ import annotations

import json
import logging
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any

import pandas as pd

# ============================================================
# PATHS & CONFIGURATION
# ============================================================
BASE_DIR = Path(".")
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
OUTPUT_DIR = BASE_DIR / "kaggle_dataset"
SPLITS_DIR = OUTPUT_DIR / "splits"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("KaggleDatasetExporter")

CORE_FILES = [
    (PROCESSED_DIR / "matches_extended.csv", "matches_extended.csv"),
    (PROCESSED_DIR / "candidate_features.csv", "candidate_features.csv"),
    (PROCESSED_DIR / "drafts_extended.csv", "drafts_extended.csv"),
    (PROCESSED_DIR / "hero_meta.csv", "hero_meta.csv"),
    (PROCESSED_DIR / "patch_changes.csv", "patch_changes.csv"),
    (PROCESSED_DIR / "meta_snapshots.csv", "meta_snapshots.csv"),
    (PROCESSED_DIR / "ranked_meta_extended.csv", "ranked_meta_extended.csv"),
    (PROCESSED_DIR / "temporal_split_manifest.csv", "temporal_split_manifest.csv"),
    (PROCESSED_DIR / "match_meta_alignment.csv", "match_meta_alignment.csv"),
    (PROCESSED_DIR / "rag_evaluation_cases.csv", "rag_evaluation_cases.csv"),
    (REPORTS_DIR / "feature_sets.json", "feature_sets.json"),
    (REPORTS_DIR / "decision_time_feature_matrix.csv", "decision_time_feature_matrix.csv"),
    (REPORTS_DIR / "final_leakage_matrix.csv", "final_leakage_matrix.csv"),
    (REPORTS_DIR / "patch_holdout_plan.csv", "patch_holdout_plan.csv"),
    (REPORTS_DIR / "dataset_manifest.json", "dataset_manifest.json"),
    (REPORTS_DIR / "baseline_protocol.md", "baseline_protocol.md"),
    (REPORTS_DIR / "metrics_contract.md", "metrics_contract.md"),
    (REPORTS_DIR / "target_definition.md", "target_definition.md"),
    (REPORTS_DIR / "preprocessing_contract.md", "preprocessing_contract.md"),
    (REPORTS_DIR / "reproducibility_contract.md", "reproducibility_contract.md"),
]


def package_core_files():
    logger.info("Packaging core dataset and protocol files into %s...", OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    copied = 0
    for src, fname in CORE_FILES:
        if src.exists():
            shutil.copy2(src, OUTPUT_DIR / fname)
            copied += 1
        else:
            logger.warning("Source file not found: %s", src)
    logger.info("Copied %d core files to %s", copied, OUTPUT_DIR)


def generate_physical_splits():
    logger.info("Generating physical train/val/test CSV splits...")

    # Load full dataset with candidate features merged
    df_matches = pd.read_csv(PROCESSED_DIR / "matches_extended.csv")
    df_feat = pd.read_csv(PROCESSED_DIR / "candidate_features.csv")

    feat_cols = [c for c in df_feat.columns if c not in df_matches.columns or c == "match_id"]
    df_full = pd.merge(df_matches, df_feat[feat_cols], on="match_id")

    split_manifest = pd.read_csv(PROCESSED_DIR / "temporal_split_manifest.csv")
    manifest_summary = []

    # 1. Protocol A: Forward Patch Expanding Window
    proto_a = split_manifest[split_manifest["protocol"] == "PROTOCOL_A_FORWARD_PATCH"]
    for _, r in proto_a.iterrows():
        fold_id = r["fold_id"].lower().replace("-", "_")
        train_p = r["train_patches"].split(";")
        val_p = r["val_patches"].split(";")
        test_p = r["test_patches"].split(";")

        df_tr = df_full[df_full["patch_version"].isin(train_p)]
        df_va = df_full[df_full["patch_version"].isin(val_p)]
        df_te = df_full[df_full["patch_version"].isin(test_p)]

        tr_path = SPLITS_DIR / f"{fold_id}_train.csv"
        va_path = SPLITS_DIR / f"{fold_id}_val.csv"
        te_path = SPLITS_DIR / f"{fold_id}_test.csv"

        df_tr.to_csv(tr_path, index=False, encoding="utf-8")
        df_va.to_csv(va_path, index=False, encoding="utf-8")
        df_te.to_csv(te_path, index=False, encoding="utf-8")

        manifest_summary.append({
            "fold_id": r["fold_id"],
            "protocol": "Protocol A (Forward Patch)",
            "train_file": tr_path.name,
            "train_count": len(df_tr),
            "train_patches": r["train_patches"],
            "val_file": va_path.name,
            "val_count": len(df_va),
            "val_patches": r["val_patches"],
            "test_file": te_path.name,
            "test_count": len(df_te),
            "test_patches": r["test_patches"],
        })

    # 2. Protocol B: Within-Patch Chronological Holdout (only valid >= 40)
    proto_b = split_manifest[split_manifest["protocol"] == "PROTOCOL_B_WITHIN_PATCH"]
    for _, r in proto_b.iterrows():
        if "NOT_RELIABLE" in str(r["split_validity"]):
            continue

        patch = r["train_patches"]
        patch_tag = patch.replace(".", "_")
        p_matches = df_full[df_full["patch_version"] == patch].sort_values(by="temporal_index")

        n = len(p_matches)
        n_tr = int(n * 0.70)
        n_va = int(n * 0.15)

        df_tr = p_matches.iloc[:n_tr]
        df_va = p_matches.iloc[n_tr:n_tr + n_va]
        df_te = p_matches.iloc[n_tr + n_va:]

        tr_path = SPLITS_DIR / f"fold_b_{patch_tag}_train.csv"
        va_path = SPLITS_DIR / f"fold_b_{patch_tag}_val.csv"
        te_path = SPLITS_DIR / f"fold_b_{patch_tag}_test.csv"

        df_tr.to_csv(tr_path, index=False, encoding="utf-8")
        df_va.to_csv(va_path, index=False, encoding="utf-8")
        df_te.to_csv(te_path, index=False, encoding="utf-8")

        manifest_summary.append({
            "fold_id": r["fold_id"],
            "protocol": "Protocol B (Within-Patch 70/15/15)",
            "train_file": tr_path.name,
            "train_count": len(df_tr),
            "train_patches": patch,
            "val_file": va_path.name,
            "val_count": len(df_va),
            "val_patches": patch,
            "test_file": te_path.name,
            "test_count": len(df_te),
            "test_patches": patch,
        })

    # Save summary manifest
    df_splits_manifest = pd.DataFrame(manifest_summary)
    splits_summary_path = SPLITS_DIR / "splits_manifest.csv"
    df_splits_manifest.to_csv(splits_summary_path, index=False, encoding="utf-8")
    logger.info("Saved splits manifest to %s (%d folds)", splits_summary_path, len(df_splits_manifest))
    return df_splits_manifest


def create_zip_archive():
    zip_path = BASE_DIR / "kaggle_dataset.zip"
    logger.info("Compressing %s into %s...", OUTPUT_DIR, zip_path)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for file in OUTPUT_DIR.rglob("*"):
            if file.is_file():
                arcname = file.relative_to(OUTPUT_DIR)
                zipf.write(file, arcname)

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    logger.info("Successfully created archive: %s (%.2f MB)", zip_path, size_mb)
    return zip_path, size_mb


def write_readme():
    readme_path = OUTPUT_DIR / "README.md"
    content = """# MLBB Dynamic Dataset: Kaggle Research Package
## "Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics"

**Dataset Version**: `EXP-BASE-v1.0`  
**Total Competitive Matches**: 286 matches  
**Tournaments**: M4, M5, M6, MPL ID S12, MPL ID S13, MPL ID S14  
**Patches**: 1.7.44, 1.8.20, 1.8.44, 1.8.84, 1.9.20, 1.9.32  
**Temporal Span**: 2023-01-07 to 2024-12-15 (~2 years)  

---

## Folder Structure

```
kaggle_dataset/
├── README.md                           # Documentation
├── dataset_manifest.json               # SHA-256 cryptographic manifest
├── matches_extended.csv                # 286 complete matches (metadata)
├── candidate_features.csv              # 286 matches x 53 pre-match features
├── drafts_extended.csv                 # 5,719 draft actions
├── hero_meta.csv                       # 133 canonical heroes
├── patch_changes.csv                   # 148 patch changes
├── meta_snapshots.csv                  # Multi-patch tier snapshots
├── ranked_meta_extended.csv            # 134 ranked records
├── temporal_split_manifest.csv         # Temporal fold definitions
├── patch_holdout_plan.csv              # Unseen patch holdout scenarios
├── feature_sets.json                   # SET A (12), SET B (20), SET C (43)
├── decision_time_feature_matrix.csv    # Feature availability per stage
├── final_leakage_matrix.csv            # Leakage classification
├── baseline_protocol.md                # Non-training baseline standards
├── metrics_contract.md                 # Evaluation metrics formulas
├── target_definition.md                # Target and decision boundaries
├── preprocessing_contract.md           # In-fold transformation rules
└── splits/                             # Physical pre-partitioned fold CSVs
    ├── splits_manifest.csv             # Index of all split files
    ├── fold_a1_train.csv (75 matches)  # M4 (Patch 1.7.44)
    ├── fold_a1_val.csv   (36 matches)  # MPL S12 (Patch 1.8.20)
    ├── fold_a1_test.csv  (57 matches)  # M5 (Patch 1.8.44)
    ├── fold_a2_train.csv (111 matches) # M4 + MPL S12
    ├── fold_a2_val.csv   (57 matches)  # M5
    ├── fold_a2_test.csv  (34 matches)  # MPL S13 (Patch 1.8.84)
    ├── fold_a3_train.csv (168 matches) # M4 + S12 + M5
    ├── fold_a3_val.csv   (34 matches)  # MPL S13
    ├── fold_a3_test.csv  (35 matches)  # MPL S14 (Patch 1.9.20)
    ├── fold_a4_train.csv (202 matches) # M4 + S12 + M5 + S13
    ├── fold_a4_val.csv   (35 matches)  # MPL S14
    ├── fold_a4_test.csv  (49 matches)  # M6 (Patch 1.9.32)
    └── fold_b_*                        # Within-patch 70/15/15 splits
```

---

## How to Use on Kaggle

1. In Kaggle, click **Datasets** -> **New Dataset** -> Upload `kaggle_dataset.zip` (or the folder).
2. Name the dataset: `mlbb-dynamic-dataset`.
3. In your Kaggle Notebook (`notebooks/E01_XGBoost_Draft_Win_Prediction_Kaggle.ipynb`), click **Add Data** -> Select `mlbb-dynamic-dataset`.
4. Run the notebook. It will auto-discover the dataset and evaluate all models seamlessly!
"""
    readme_path.write_text(content, encoding="utf-8")
    logger.info("Saved README to %s", readme_path)


def main():
    print()
    print("=" * 70)
    print("TAHAP 35: EXPORT & PACKAGE KAGGLE DATASET WITH SPLITS")
    print("=" * 70)
    print()

    package_core_files()
    df_splits = generate_physical_splits()
    write_readme()
    zip_path, size_mb = create_zip_archive()

    print("\nPHYSICAL SPLITS GENERATED:")
    print("-" * 70)
    cols = ["fold_id", "protocol", "train_file", "train_count", "val_file", "val_count", "test_file", "test_count"]
    print(df_splits[cols].to_string(index=False))
    print("-" * 70)
    print(f"Dataset Folder Location : {OUTPUT_DIR.resolve()}")
    print(f"Splits Folder Location  : {SPLITS_DIR.resolve()}")
    print(f"ZIP Archive Location    : {zip_path.resolve()} ({size_mb:.2f} MB)")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
