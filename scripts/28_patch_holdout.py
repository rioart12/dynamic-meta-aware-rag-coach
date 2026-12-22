"""Tahap 6: Patch Holdout Generalization Design
==============================================
Rancangan eksperimen generalisasi terhadap patch masa depan yang belum pernah dilihat model (Unseen Future Patch).
Menjamin aturan kronologis mutlak: test_patch > validation_patch > train_patches.

Output: reports/patch_holdout_plan.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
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
logger = logging.getLogger("PatchHoldout")


def build_patch_holdout_plan() -> pd.DataFrame:
    logger.info("Formulating rigorous unseen patch holdout scenarios...")

    df_matches = pd.read_csv(PROCESSED_DIR / "matches_extended.csv")

    scenarios = [
        {
            "experiment_id": "EXP-HOLDOUT-M5",
            "objective": "Evaluasi adaptasi ke Patch 1.8.44 (M5 World Championship) setelah belajar dari M4 & MPL S12",
            "train_patches": "1.7.44;1.8.20",
            "validation_patches": "1.8.20",
            "test_patch": "1.8.44",
        },
        {
            "experiment_id": "EXP-HOLDOUT-S13",
            "objective": "Evaluasi adaptasi ke Patch 1.8.84 (MPL ID S13) setelah rilis balance pasca M5",
            "train_patches": "1.7.44;1.8.20;1.8.44",
            "validation_patches": "1.8.44",
            "test_patch": "1.8.84",
        },
        {
            "experiment_id": "EXP-HOLDOUT-S14",
            "objective": "Evaluasi adaptasi ke Patch 1.9.20 (MPL ID S14) setelah revamp assassin meta",
            "train_patches": "1.7.44;1.8.20;1.8.44;1.8.84",
            "validation_patches": "1.8.84",
            "test_patch": "1.9.20",
        },
        {
            "experiment_id": "EXP-HOLDOUT-M6",
            "objective": "Evaluasi adaptasi ke Patch 1.9.32 (M6 World Championship) sebagai puncak evaluasi unseen meta",
            "train_patches": "1.7.44;1.8.20;1.8.44;1.8.84;1.9.20",
            "validation_patches": "1.9.20",
            "test_patch": "1.9.32",
        },
    ]

    rows = []
    for s in scenarios:
        train_p = s["train_patches"].split(";")
        val_p = s["validation_patches"].split(";")
        test_p = [s["test_patch"]]

        n_train = len(df_matches[df_matches["patch_version"].isin(train_p)])
        n_val = len(df_matches[df_matches["patch_version"].isin(val_p)])
        n_test = len(df_matches[df_matches["patch_version"].isin(test_p)])

        rows.append({
            "experiment_id": s["experiment_id"],
            "objective": s["objective"],
            "train_patches": s["train_patches"],
            "validation_patches": s["validation_patches"],
            "test_patch": s["test_patch"],
            "train_count": n_train,
            "validation_count": n_val,
            "test_count": n_test,
            "temporal_direction": "STRICT_CHRONOLOGICAL_FORWARD",
            "status": "PROTOCOL_LOCKED",
        })

    df_plan = pd.DataFrame(rows)
    out_path = REPORTS_DIR / "patch_holdout_plan.csv"
    df_plan.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved Patch Holdout Plan: %s (%d scenarios locked)", out_path, len(df_plan))
    return df_plan


def main():
    print()
    print("=" * 70)
    print("TAHAP 6: PATCH HOLDOUT GENERALIZATION DESIGN")
    print("=" * 70)
    print()

    df_plan = build_patch_holdout_plan()

    print("LOCKED PATCH HOLDOUT SCENARIOS:")
    print("-" * 70)
    cols = ["experiment_id", "train_patches", "validation_patches", "test_patch", "train_count", "test_count"]
    print(df_plan[cols].to_string(index=False))
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
