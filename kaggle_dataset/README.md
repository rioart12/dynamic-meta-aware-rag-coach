# MLBB Dynamic Dataset: Kaggle Research Package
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
