"""Tahap 8: Patch Normalization Registry
========================================
Membangun registri patch terstandardisasi yang memetakan setiap versi patch mentah (raw_patch)
ke komponen major, minor, dan hotfix/sub-letter tanpa menghapus informasi sub-versi.
Contoh: '2.1.95a' dipertahankan ke komponen hotfix 'a' untuk analisis meta adaptation.

Output: mlbb_dynamic_dataset/processed/patch_registry.csv
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List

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
logger = logging.getLogger("PatchRegistry")


def parse_patch_version(raw_patch: str) -> Dict[str, Any]:
    """Parse patch string into major, minor, and hotfix parts preserving letter sub-patches."""
    raw = str(raw_patch).strip()

    # Pattern e.g. 1.8.44, 2.1.95a, 1.9.32b
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)([a-zA-Z]*)$", raw)
    if m:
        major = int(m.group(1))
        minor = int(m.group(2))
        build = int(m.group(3))
        hotfix = m.group(4) if m.group(4) else "0"
        normalized = f"{major}.{minor}.{build}{hotfix if hotfix != '0' else ''}"
        return {
            "raw_patch": raw,
            "normalized_patch": normalized,
            "patch_major": major,
            "patch_minor": minor,
            "patch_build": build,
            "patch_hotfix": hotfix,
            "is_valid": True,
        }

    # Two part pattern e.g. 1.8
    m2 = re.match(r"^(\d+)\.(\d+)$", raw)
    if m2:
        return {
            "raw_patch": raw,
            "normalized_patch": f"{m2.group(1)}.{m2.group(2)}.0",
            "patch_major": int(m2.group(1)),
            "patch_minor": int(m2.group(2)),
            "patch_build": 0,
            "patch_hotfix": "0",
            "is_valid": True,
        }

    return {
        "raw_patch": raw,
        "normalized_patch": raw,
        "patch_major": 0,
        "patch_minor": 0,
        "patch_build": 0,
        "patch_hotfix": "UNKNOWN",
        "is_valid": False,
    }


def build_patch_registry() -> pd.DataFrame:
    logger.info("Scanning all observed patch strings across datasets...")

    observed_patches: Dict[str, List[str]] = {}

    # Check matches, drafts, patches, snapshots
    for fname in ["matches.csv", "liquipedia_matches.csv", "patch_changes.csv", "meta_snapshots.csv"]:
        fpath = PROCESSED_DIR / fname
        if fpath.exists():
            df = pd.read_csv(fpath)
            col = [c for c in df.columns if "patch" in c.lower()]
            if col:
                for p in df[col[0]].dropna().unique():
                    p_str = str(p).strip()
                    observed_patches.setdefault(p_str, []).append(fname)

    registry_rows = []
    for raw_p, sources in sorted(observed_patches.items()):
        parsed = parse_patch_version(raw_p)
        parsed["sources"] = "; ".join(sources)
        registry_rows.append(parsed)

    df_reg = pd.DataFrame(registry_rows)
    df_reg = df_reg.sort_values(by=["patch_major", "patch_minor", "patch_build", "patch_hotfix"]).reset_index(drop=True)

    out_path = PROCESSED_DIR / "patch_registry.csv"
    df_reg.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved patch registry: %s (%d patches registered)", out_path, len(df_reg))
    return df_reg


def main():
    print()
    print("=" * 70)
    print("TAHAP 8: PATCH NORMALIZATION REGISTRY")
    print("=" * 70)
    print()

    df_reg = build_patch_registry()

    print("REGISTERED PATCHES:")
    print("-" * 70)
    cols = ["raw_patch", "normalized_patch", "patch_major", "patch_minor", "patch_build", "patch_hotfix", "sources"]
    print(df_reg[cols].to_string(index=False))
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
