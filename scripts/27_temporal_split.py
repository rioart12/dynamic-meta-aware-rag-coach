"""Tahap 5: Temporal Split Design & Manifest Generator
=====================================================
Membangun rancangan pemisahan data temporal multi-patch:
1. Protocol A: Forward Patch Evaluation (Expanding Chronological Window lintas versi patch)
2. Protocol B: Within-Patch Chronological Holdout (70% Dev, 15% Val, 15% Test jika sampel >= 40,
   jika < 40 ditandai NOT_RELIABLE).

PENTING: TIDAK ADA RANDOM SHUFFLE. TIDAK ADA MODEL TRAINING.
Output: mlbb_dynamic_dataset/processed/temporal_split_manifest.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd

# ============================================================
# PATHS & LOGGING
# ============================================================
BASE_DIR = Path(".")
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("TemporalSplit")

CHRONO_PATCHES = ["1.7.44", "1.8.20", "1.8.44", "1.8.84", "1.9.20", "1.9.32"]


def build_temporal_split_manifest() -> pd.DataFrame:
    logger.info("Generating temporal split manifests for Protocol A and Protocol B...")

    df_matches = pd.read_csv(PROCESSED_DIR / "matches_extended.csv")

    split_rows: List[Dict[str, Any]] = []

    # =========================================================
    # PROTOCOL A: FORWARD PATCH EXPANDING WINDOW
    # =========================================================
    # We create 4 sequential expansion folds
    folds = [
        ("FOLD-A1", ["1.7.44"], ["1.8.20"], ["1.8.44"]),
        ("FOLD-A2", ["1.7.44", "1.8.20"], ["1.8.44"], ["1.8.84"]),
        ("FOLD-A3", ["1.7.44", "1.8.20", "1.8.44"], ["1.8.84"], ["1.9.20"]),
        ("FOLD-A4", ["1.7.44", "1.8.20", "1.8.44", "1.8.84"], ["1.9.20"], ["1.9.32"]),
    ]

    for fold_id, train_p, val_p, test_p in folds:
        train_m = df_matches[df_matches["patch_version"].isin(train_p)]
        val_m = df_matches[df_matches["patch_version"].isin(val_p)]
        test_m = df_matches[df_matches["patch_version"].isin(test_p)]

        split_rows.append({
            "protocol": "PROTOCOL_A_FORWARD_PATCH",
            "fold_id": fold_id,
            "train_patches": ";".join(train_p),
            "val_patches": ";".join(val_p),
            "test_patches": ";".join(test_p),
            "train_count": len(train_m),
            "val_count": len(val_m),
            "test_count": len(test_m),
            "total_samples": len(train_m) + len(val_m) + len(test_m),
            "split_validity": "VALID_CHRONOLOGICAL_CROSS_PATCH",
            "scientific_rationale": "Uji adaptasi meta terhadap patch baru masa depan tanpa kebocoran retrospektif.",
        })

    # =========================================================
    # PROTOCOL B: WITHIN-PATCH CHRONOLOGICAL HOLDOUT
    # =========================================================
    for patch in CHRONO_PATCHES:
        p_matches = df_matches[df_matches["patch_version"] == patch].sort_values(by="temporal_index")
        n = len(p_matches)

        if n >= 40:
            n_train = int(n * 0.70)
            n_val = int(n * 0.15)
            n_test = n - n_train - n_val
            validity = "VALID_WITHIN_PATCH_HOLDOUT"
            rationale = f"Jumlah sampel memadai ({n} matches) untuk partisi kronologis 70/15/15."
        else:
            n_train = int(n * 0.70)
            n_val = int(n * 0.15)
            n_test = n - n_train - n_val
            validity = "NOT_RELIABLE (SAMPLE_TOO_SMALL)"
            rationale = f"Jumlah sampel ({n} matches) terlalu sedikit untuk split 3 arah yang bertenaga statistik."

        split_rows.append({
            "protocol": "PROTOCOL_B_WITHIN_PATCH",
            "fold_id": f"FOLD-B-{patch.replace('.', '_')}",
            "train_patches": patch,
            "val_patches": patch,
            "test_patches": patch,
            "train_count": n_train,
            "val_count": n_val,
            "test_count": n_test,
            "total_samples": n,
            "split_validity": validity,
            "scientific_rationale": rationale,
        })

    df_manifest = pd.DataFrame(split_rows)
    out_path = PROCESSED_DIR / "temporal_split_manifest.csv"
    df_manifest.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved Temporal Split Manifest: %s (%d folds defined)", out_path, len(df_manifest))
    return df_manifest


def main():
    print()
    print("=" * 70)
    print("TAHAP 5: TEMPORAL SPLIT DESIGN & MANIFEST")
    print("=" * 70)
    print()

    df_m = build_temporal_split_manifest()

    print("TEMPORAL SPLIT MANIFEST SUMMARY:")
    print("-" * 70)
    cols = ["protocol", "fold_id", "train_patches", "val_patches", "test_patches", "train_count", "val_count", "test_count", "split_validity"]
    print(df_m[cols].to_string(index=False))
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
