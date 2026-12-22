"""MLBB Dynamic Dataset Downloader
================================
Mengumpulkan sumber data untuk penelitian:
"Dynamic Meta-Aware MLBB AI Coach"

Sources:
1. MLBB-API (GitHub)
2. MLBB Build Analyser (GitHub)
3. MLBB Meta Advisor (Web snapshot)
4. MLBB Lab (Web snapshot)
5. Kaggle M7 World Championship 2026 (Optional)

Output: mlbb_dynamic_dataset/
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = Path("mlbb_dynamic_dataset")
RAW_DIR = BASE_DIR / "raw"
PROCESSED_DIR = BASE_DIR / "processed"
METADATA_DIR = BASE_DIR / "metadata"

REQUEST_TIMEOUT = 30
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/139.0 Safari/537.36"
    )
}

SOURCES = {
    "mlbb_api": {
        "type": "git",
        "url": "https://github.com/sukirman1901/MLBB-API.git",
        "path": RAW_DIR / "mlbb_api",
    },
    "build_analyser": {
        "type": "git",
        "url": "https://github.com/Linconius/MLBB-Build-Analyser.git",
        "path": RAW_DIR / "build_analyser",
    },
    "meta_advisor": {
        "type": "web",
        "url": "https://www.mlbbadvisor.com/",
        "path": RAW_DIR / "meta_advisor",
    },
    "meta_advisor_meta": {
        "type": "web",
        "url": "https://www.mlbbadvisor.com/meta",
        "path": RAW_DIR / "meta_advisor",
    },
    "mlbb_lab_reports": {
        "type": "web",
        "url": "https://meta.mlbblab.com/reports",
        "path": RAW_DIR / "mlbb_lab",
    },
    "m7_2026_kaggle": {
        "type": "kaggle",
        "dataset": "double0x2/m7-world-championship-2026-mlbb-result-stats",
        "path": RAW_DIR / "kaggle" / "m7_2026",
    },
}

# ============================================================
# LOGGING
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("MLBB-Dataset")

# ============================================================
# DIRECTORY
# ============================================================
def create_directories() -> None:
    """Create the required dataset directories."""
    for directory in [
        BASE_DIR,
        RAW_DIR,
        PROCESSED_DIR,
        METADATA_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
    logger.info("Dataset directories ready.")

# ============================================================
# GIT CLONE / UPDATE
# ============================================================
def clone_or_update_repo(
    url: str,
    destination: Path,
) -> bool:
    """Clone repository if missing. Pull latest version if already exists."""
    try:
        if destination.exists() and (destination / ".git").exists():
            logger.info("Updating repository: %s", destination)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(destination),
                    "pull",
                    "--ff-only",
                ],
                check=True,
            )
        else:
            if destination.exists():
                shutil.rmtree(destination)
            logger.info("Cloning: %s", url)
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    url,
                    str(destination),
                ],
                check=True,
            )
        logger.info("Repository ready: %s", destination)
        return True
    except subprocess.CalledProcessError as exc:
        logger.error("Git operation failed for %s: %s", url, exc)
        return False
    except FileNotFoundError:
        logger.error("Git tidak ditemukan. Install Git terlebih dahulu.")
        return False

# ============================================================
# WEB SNAPSHOT
# ============================================================
def download_web_page(
    url: str,
    destination_dir: Path,
    filename: str,
) -> bool:
    """Download public web page and save raw HTML."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    try:
        logger.info("Downloading: %s", url)
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        html_path = destination_dir / filename
        html_path.write_text(
            response.text,
            encoding="utf-8",
        )
        logger.info(
            "Saved: %s (%d bytes)",
            html_path,
            len(response.content),
        )
        return True
    except requests.RequestException as exc:
        logger.error(
            "Failed downloading %s: %s",
            url,
            exc,
        )
        return False

# ============================================================
# KAGGLE
# ============================================================
def download_kaggle_dataset(
    dataset: str,
    destination: Path,
) -> bool:
    """Download dataset using Kaggle CLI. Optional."""
    destination.mkdir(parents=True, exist_ok=True)
    try:
        logger.info(
            "Downloading Kaggle dataset: %s",
            dataset,
        )
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                dataset,
                "-p",
                str(destination),
                "--unzip",
            ],
            check=True,
        )
        logger.info(
            "Kaggle dataset downloaded: %s",
            destination,
        )
        return True
    except FileNotFoundError:
        logger.warning(
            "Kaggle CLI belum terinstall (opsional)."
        )
        return False
    except subprocess.CalledProcessError as exc:
        logger.error(
            "Kaggle download gagal: %s",
            exc,
        )
        return False

# ============================================================
# FILE INVENTORY
# ============================================================
def build_inventory() -> list[dict]:
    """Create inventory of all downloaded files."""
    inventory = []
    for path in RAW_DIR.rglob("*"):
        if not path.is_file():
            continue
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        inventory.append(
            {
                "path": str(path.relative_to(BASE_DIR)),
                "size_bytes": size,
                "extension": path.suffix.lower(),
            }
        )
    return inventory

# ============================================================
# METADATA
# ============================================================
def save_metadata(
    results: dict,
    inventory: list[dict],
) -> None:
    metadata = {
        "dataset_name": "MLBB Dynamic Meta Dataset",
        "purpose": (
            "Dataset for Dynamic Meta-Aware "
            "Mobile Legends AI Coach research"
        ),
        "download_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "sources": results,
        "file_count": len(inventory),
        "files": inventory,
    }
    output = METADATA_DIR / "download_metadata.json"
    output.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Metadata saved: %s",
        output,
    )

# ============================================================
# MAIN
# ============================================================
def main() -> None:
    print()
    print("=" * 70)
    print("MLBB DYNAMIC META DATASET DOWNLOADER")
    print("=" * 70)
    print()

    create_directories()
    results = {}

    # 1. MLBB-API
    source = SOURCES["mlbb_api"]
    results["mlbb_api"] = clone_or_update_repo(
        source["url"],
        source["path"],
    )

    # 2. BUILD ANALYSER
    source = SOURCES["build_analyser"]
    results["build_analyser"] = clone_or_update_repo(
        source["url"],
        source["path"],
    )

    # 3. META ADVISOR
    results["meta_advisor"] = download_web_page(
        SOURCES["meta_advisor"]["url"],
        SOURCES["meta_advisor"]["path"],
        "home.html",
    )
    results["meta_advisor_meta"] = download_web_page(
        SOURCES["meta_advisor_meta"]["url"],
        SOURCES["meta_advisor_meta"]["path"],
        "meta.html",
    )

    # 4. MLBB LAB
    results["mlbb_lab_reports"] = download_web_page(
        SOURCES["mlbb_lab_reports"]["url"],
        SOURCES["mlbb_lab_reports"]["path"],
        "reports.html",
    )

    # 5. KAGGLE M7 2026 (optional)
    results["m7_2026_kaggle"] = download_kaggle_dataset(
        SOURCES["m7_2026_kaggle"]["dataset"],
        SOURCES["m7_2026_kaggle"]["path"],
    )

    # INVENTORY
    inventory = build_inventory()
    save_metadata(
        results,
        inventory,
    )

    # SUMMARY
    print()
    print("=" * 70)
    print("DOWNLOAD SUMMARY")
    print("=" * 70)
    for source_name, status in results.items():
        status_text = (
            "SUCCESS" if status else "FAILED / OPTIONAL"
        )
        print(f"{source_name:30} -> {status_text}")
    print()
    print(f"Files collected : {len(inventory)}")
    print(f"Dataset folder : {BASE_DIR.resolve()}")
    print()

if __name__ == "__main__":
    main()
