"""Tahap 1: Raw Data Source Inventory
=====================================
Memindai seluruh direktori proyek untuk menemukan dan mencatat seluruh sumber data mentah
(JSON, CSV, Parquet, HTML) beserta estimasi record, ketersediaan tanggal, patch, draft, dan hasil pertandingan.

Output: reports/source_inventory.csv
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

# ============================================================
# SETUP & PATHS
# ============================================================
BASE_DIR = Path(".")
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("SourceInventory")


def inspect_json(path: Path) -> tuple[int, bool, bool, bool, bool]:
    """Return (record_count, has_date, has_patch, has_draft, has_result)."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
        
        target = data
        if isinstance(data, dict):
            if "data" in data and isinstance(data["data"], list):
                target = data["data"]
            elif "matches" in data and isinstance(data["matches"], list):
                target = data["matches"]
            elif "hero_adjustments" in data:
                target = data["hero_adjustments"]

        count = len(target) if isinstance(target, (list, dict)) else 1

        sample_str = str(data)[:2000].lower()
        has_date = "date" in sample_str or "2023" in sample_str or "2024" in sample_str or "2026" in sample_str
        has_patch = "patch" in sample_str
        has_draft = "draft" in sample_str or "pick" in sample_str or "ban" in sample_str
        has_result = "winner" in sample_str or "score" in sample_str or "win_rate" in sample_str

        return count, has_date, has_patch, has_draft, has_result
    except Exception:
        return 0, False, False, False, False


def scan_sources() -> List[Dict[str, Any]]:
    logger.info("Scanning project for raw and structured sources...")
    inventory = []

    # Target scan roots
    scan_dirs = [
        BASE_DIR / "mlbb_dynamic_dataset" / "raw",
        BASE_DIR / "mlbb_dynamic_dataset" / "processed",
        BASE_DIR / "mlbb_dynamic_dataset" / "metadata",
    ]

    for root_dir in scan_dirs:
        if not root_dir.exists():
            continue

        for p in root_dir.rglob("*"):
            if not p.is_file() or p.name.startswith("."):
                continue

            suffix = p.suffix.lower()
            if suffix not in [".json", ".csv", ".html", ".parquet"]:
                continue

            rel_path = str(p.relative_to(BASE_DIR)).replace("\\", "/")

            # Infer source category
            if "mlbb_api" in rel_path:
                source = "MLBB-API"
            elif "build_analyser" in rel_path:
                source = "MLBB Build Analyser"
            elif "meta_advisor" in rel_path:
                source = "MLBB Meta Advisor"
            elif "mlbb_lab" in rel_path:
                source = "MLBB Lab"
            elif "liquipedia" in rel_path:
                source = "Liquipedia"
            elif "processed" in rel_path:
                source = "Processed Pipeline"
            elif "metadata" in rel_path:
                source = "System Metadata"
            else:
                source = "Local Source"

            # Check contents
            if suffix == ".json":
                rec_count, has_date, has_patch, has_draft, has_result = inspect_json(p)
            elif suffix == ".csv":
                try:
                    with open(p, "r", encoding="utf-8", errors="ignore") as f:
                        lines = sum(1 for _ in f)
                    rec_count = max(0, lines - 1)
                except Exception:
                    rec_count = 0
                sample = p.read_text(encoding="utf-8", errors="ignore")[:1500].lower()
                has_date = "date" in sample
                has_patch = "patch" in sample
                has_draft = "draft" in sample or "pick" in sample or "ban" in sample
                has_result = "win" in sample or "winner" in sample
            elif suffix == ".html":
                rec_count = 1
                sample = p.read_text(encoding="utf-8", errors="ignore")[:3000].lower()
                has_date = "date" in sample or "updated" in sample or "2026" in sample
                has_patch = "patch" in sample
                has_draft = "draft" in sample or "pick" in sample or "tier" in sample
                has_result = "win" in sample or "rate" in sample
            else:
                rec_count, has_date, has_patch, has_draft, has_result = 0, False, False, False, False

            # Notes
            notes = []
            if "m5_knockout" in rel_path:
                notes.append("Official 57 match M5 Knockout records with 5v5 draft")
            elif "hero-meta" in rel_path or "hero_meta" in rel_path:
                notes.append("Canonical hero definitions and base attributes")
            elif "changelog" in rel_path or "patches" in rel_path:
                notes.append("Patch balance logs and dev notes")
            elif "meta.html" in rel_path:
                notes.append("Web snapshot of current tier list and pick/ban rates")
            elif "reports.html" in rel_path:
                notes.append("Web snapshot of tournament report overview")

            inventory.append({
                "source": source,
                "path": rel_path,
                "file_type": suffix.replace(".", "").upper(),
                "record_estimate": rec_count,
                "date_available": has_date,
                "patch_available": has_patch,
                "draft_available": has_draft,
                "result_available": has_result,
                "notes": "; ".join(notes) if notes else "General metadata/data asset",
            })

    return inventory


def main():
    print()
    print("=" * 70)
    print("TAHAP 1: SOURCE INVENTORY AUDIT")
    print("=" * 70)
    print()

    inventory = scan_sources()

    out_path = REPORTS_DIR / "source_inventory.csv"
    keys = ["source", "path", "file_type", "record_estimate", "date_available", "patch_available", "draft_available", "result_available", "notes"]

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(inventory)

    logger.info("Saved Source Inventory: %s (%d files cataloged)", out_path, len(inventory))

    # Summary by source
    source_counts = {}
    for item in inventory:
        source_counts[item["source"]] = source_counts.get(item["source"], 0) + 1

    print()
    print("CATALOGED FILES BY SOURCE:")
    print("-" * 70)
    for src, count in sorted(source_counts.items(), key=lambda x: -x[1]):
        print(f"  {src:<25}: {count:>4} files")

    print()
    print(f"Total Sources Cataloged: {len(inventory)} files -> {out_path.resolve()}")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
