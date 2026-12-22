"""Tahap 1: Dataset Lock & Cryptographic Manifest Builder
=========================================================
Membangun manifes dataset yang immutable (tidak dapat diubah) dengan menghitung
checksum SHA-256, jumlah baris/kolom, rentang temporal, dan jumlah patch
pada 7 dataset inti hasil ekspansi.

Output: reports/dataset_manifest.json
Version: EXP-BASE-v1.0
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

# ============================================================
# PATHS & CONFIGURATION
# ============================================================
BASE_DIR = Path(".")
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("DatasetLock")

MANIFEST_FILES = [
    "matches_extended.csv",
    "drafts_extended.csv",
    "hero_meta.csv",
    "patch_changes.csv",
    "meta_snapshots.csv",
    "ranked_meta_extended.csv",
    "candidate_features.csv",
]


def calculate_sha256(file_path: Path) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return "sha256:" + sha.hexdigest()


def build_dataset_manifest() -> Dict[str, Any]:
    logger.info("Locking datasets into cryptographic manifest EXP-BASE-v1.0...")

    files_manifest = []

    for fname in MANIFEST_FILES:
        fpath = PROCESSED_DIR / fname
        if not fpath.exists():
            logger.error("Required dataset file not found: %s", fpath)
            continue

        sha = calculate_sha256(fpath)
        df = pd.read_csv(fpath)
        row_count, col_count = df.shape

        # Date range
        date_cols = [c for c in df.columns if "date" in c.lower()]
        min_date, max_date = "N/A", "N/A"
        if date_cols:
            d_series = df[date_cols[0]].dropna().astype(str)
            if not d_series.empty:
                min_date = str(d_series.min())[:10]
                max_date = str(d_series.max())[:10]

        # Patch count
        patch_cols = [c for c in df.columns if "patch" in c.lower()]
        patch_count = 0
        if patch_cols:
            patch_count = int(df[patch_cols[0]].dropna().nunique())

        files_manifest.append({
            "file": fname,
            "path": f"mlbb_dynamic_dataset/processed/{fname}",
            "sha256": sha,
            "row_count": int(row_count),
            "column_count": int(col_count),
            "min_date": min_date,
            "max_date": max_date,
            "patch_count": patch_count,
        })

    manifest = {
        "dataset_version": "EXP-BASE-v1.0",
        "manifest_timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "IMMUTABLE_LOCKED",
        "governance_rule": "READ_ONLY_REFERENCE — NO MODEL TRAINING AUTHORIZED",
        "total_files": len(files_manifest),
        "files": files_manifest,
    }

    out_path = REPORTS_DIR / "dataset_manifest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Saved Dataset Manifest: %s (%d files locked)", out_path, len(files_manifest))
    return manifest


def main():
    print()
    print("=" * 70)
    print("TAHAP 1: IMMUTABLE DATASET MANIFEST (EXP-BASE-v1.0)")
    print("=" * 70)
    print()

    manifest = build_dataset_manifest()

    print(f"Dataset Version   : {manifest['dataset_version']}")
    print(f"Lock Timestamp    : {manifest['manifest_timestamp']}")
    print(f"Locked Files Count: {manifest['total_files']}")
    print("-" * 70)
    for f in manifest["files"]:
        print(f"{f['file']:<25} | Rows: {f['row_count']:<6} | Cols: {f['column_count']:<3} | Patches: {f['patch_count']:<2} | {f['sha256'][:24]}...")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
