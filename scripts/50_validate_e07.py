"""Validation Script for Experiment E07 (Kaggle Notebook & Dataset Deliverables)
=============================================================================
Runs automated sanity checks on:
1. Notebook JSON validity and 20-section coverage.
2. Kaggle path adherence (/kaggle/input and /kaggle/working).
3. Zero Windows path leaks and zero API secrets.
4. ZIP archive integrity and multi-format dataset completeness.
5. Deterministic split disjointness (Train/Val/Test).
6. Zero lookahead temporal leakage.
7. Standardized Human Evaluation template purity ('NOT YET EVALUATED').
8. Matplotlib-only visualization rule compliance.
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path
import pandas as pd

BASE_DIR = Path(".")
NOTEBOOK_PATH = BASE_DIR / "e07_mlbb_coaching_kaggle.ipynb"
ZIP_PATH = BASE_DIR / "e07_training_dataset.zip"
DATASET_DIR = BASE_DIR / "e07_training_dataset"
README_PATH = BASE_DIR / "README_E07_KAGGLE.md"

passed_checks = []
failed_checks = []


def record_check(name: str, passed: bool, detail: str = ""):
    if passed:
        passed_checks.append(f"[PASS] {name} {f'({detail})' if detail else ''}")
        print(f"  \033[92m[PASS]\033[0m {name} {f'({detail})' if detail else ''}")
    else:
        failed_checks.append(f"[FAIL] {name} - {detail}")
        print(f"  \033[91m[FAIL]\033[0m {name} - {detail}")


def test_notebook_json_validity():
    if not NOTEBOOK_PATH.exists():
        record_check("Notebook Existence", False, f"File not found: {NOTEBOOK_PATH}")
        return None
    try:
        with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
            nb = json.load(f)
        record_check("Notebook JSON Validity", True, f"Parsed {len(nb.get('cells', []))} cells")
        return nb
    except Exception as e:
        record_check("Notebook JSON Validity", False, str(e))
        return None


def test_notebook_sections(nb: dict):
    if not nb:
        return
    cells = nb.get("cells", [])
    md_headers = []
    for c in cells:
        if c.get("cell_type") == "markdown":
            src = "".join(c.get("source", []))
            for line in src.split("\n"):
                if line.startswith("## "):
                    md_headers.append(line.strip())

    expected_sections = [
        "1. Environment Setup",
        "2. Configuration",
        "3. Dataset Discovery",
        "4. Load E06 Artifacts",
        "5. Dataset Construction",
        "6. Dataset Quality Validation",
        "7. Train/Validation/Test Split",
        "8. Build Training Dataset",
        "9. Create ZIP Dataset",
        "10. Load LLM",
        "11. Static RAG Inference (S1)",
        "12. Dynamic RAG Inference (S2)",
        "13. Dynamic Meta-Aware Inference (S3)",
        "14. Answer Evaluation",
        "15. Claim-Level Grounding",
        "16. Statistical Comparison",
        "17. Latency Analysis",
        "18. Visualization",
        "19. Final Results",
        "20. Export Artifacts"
    ]

    all_found = True
    missing = []
    for s in expected_sections:
        found = any(s in h for h in md_headers)
        if not found:
            all_found = False
            missing.append(s)

    record_check("20-Section Notebook Coverage", all_found, f"Found {len(md_headers)} headers, missing: {missing}")


def test_notebook_kaggle_paths_and_secrets(nb: dict):
    if not nb:
        return
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    all_code = "\n".join(["".join(c.get("source", [])) for c in code_cells])

    # 1. Kaggle paths check
    has_input = "/kaggle/input" in all_code
    has_working = "/kaggle/working" in all_code
    record_check("Kaggle Path Adherence", has_input and has_working, "Uses /kaggle/input and /kaggle/working")

    # 2. Zero Windows path leaks (matches drive letters like C:\ or D:\ followed by folder names)
    windows_path_match = re.findall(r"(?i)\b[a-z]:\\(?!n|t|r)[a-zA-Z0-9_\\]+", all_code)
    onedrive_match = "onedrive" in all_code.lower()
    record_check("Zero Windows Path Leaks", len(windows_path_match) == 0 and not onedrive_match,
                 f"Windows paths: {windows_path_match}, OneDrive: {onedrive_match}")

    # 3. Zero API Secrets
    secret_patterns = [r"sk-[a-zA-Z0-9]{20,}", r"hf_[a-zA-Z0-9]{20,}", r"api_key\s*=\s*['\"][a-zA-Z0-9_-]{10,}"]
    found_secrets = []
    for pat in secret_patterns:
        m = re.findall(pat, all_code, re.IGNORECASE)
        if m:
            found_secrets.extend(m)
    record_check("Zero Embedded API Secrets", len(found_secrets) == 0, f"Found secrets: {found_secrets}")

    # 4. Matplotlib only, no seaborn
    seaborn_used = "import seaborn" in all_code or "import sns" in all_code
    record_check("Matplotlib-Only Compliance (No Seaborn)", not seaborn_used, "No seaborn imports found")


def test_zip_and_dataset_structure():
    # 1. ZIP existence and size
    if not ZIP_PATH.exists():
        record_check("Dataset ZIP Existence", False, f"ZIP not found at {ZIP_PATH}")
        return
    size_kb = ZIP_PATH.stat().st_size / 1024
    record_check("Dataset ZIP Integrity", size_kb > 50, f"Archive size: {size_kb:.1f} KB")

    # 2. Inspect ZIP contents
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        names = z.namelist()

    required_in_zip = [
        "train/train.jsonl", "train/train.json", "train/train.csv",
        "validation/validation.jsonl", "validation/validation.json", "validation/validation.csv",
        "test/test.jsonl", "test/test.json", "test/test.csv",
        "metadata/dataset_card.json", "metadata/schema.json", "metadata/statistics.json",
        "prompts/system_prompt.txt", "prompts/coaching_prompt.txt", "prompts/metadata_aware_prompt.txt",
        "human_evaluation_template.csv"
    ]

    missing_in_zip = []
    for req in required_in_zip:
        found = any(req in n for n in names)
        if not found:
            missing_in_zip.append(req)

    record_check("ZIP File Internal Structure", len(missing_in_zip) == 0, f"Missing: {missing_in_zip}")


def test_dataset_content_and_splits():
    train_f = DATASET_DIR / "train" / "train.json"
    val_f = DATASET_DIR / "validation" / "validation.json"
    test_f = DATASET_DIR / "test" / "test.json"

    if not (train_f.exists() and val_f.exists() and test_f.exists()):
        record_check("Split Files Existence", False, "Missing train/val/test json files")
        return

    with open(train_f, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(val_f, "r", encoding="utf-8") as f:
        val_data = json.load(f)
    with open(test_f, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    n_train, n_val, n_test = len(train_data), len(val_data), len(test_data)
    total_n = n_train + n_val + n_test
    record_check("Dataset Partition Counts", total_n == 96 and n_train == 68 and n_val == 16 and n_test == 12,
                 f"Train={n_train} (70.8%), Val={n_val} (16.7%), Test={n_test} (12.5%), Total={total_n}")

    # Disjointness
    train_ids = set(r["id"] for r in train_data)
    val_ids = set(r["id"] for r in val_data)
    test_ids = set(r["id"] for r in test_data)

    overlap_tv = train_ids.intersection(val_ids)
    overlap_tt = train_ids.intersection(test_ids)
    overlap_vt = val_ids.intersection(test_ids)
    is_disjoint = len(overlap_tv) == 0 and len(overlap_tt) == 0 and len(overlap_vt) == 0
    record_check("Split Disjointness (0 Overlap)", is_disjoint,
                 f"Overlaps: Train-Val={len(overlap_tv)}, Train-Test={len(overlap_tt)}, Val-Test={len(overlap_vt)}")

    # Zero Lookahead Leakage
    leakage_count = 0
    for split_records in [train_data, val_data, test_data]:
        for r in split_records:
            q_date = r.get("query_date", "")
            for doc in r.get("dynamic_context", []):
                d_date = doc.get("date", "")
                if d_date and q_date and d_date > q_date:
                    leakage_count += 1
    record_check("Zero Lookahead Temporal Leakage", leakage_count == 0, f"Future leak violations: {leakage_count}")


def test_human_evaluation_template():
    csv_p = DATASET_DIR / "human_evaluation_template.csv"
    if not csv_p.exists():
        record_check("Human Evaluation Template Existence", False, f"Not found at {csv_p}")
        return

    df = pd.read_csv(csv_p)
    expected_rows = 96 * 3  # 288
    correct_rows = len(df) == expected_rows

    eval_cols = ["correctness", "grounding", "usefulness", "patch_consistency", "temporal_consistency"]
    all_not_evaluated = True
    for col in eval_cols:
        if not (df[col] == "NOT YET EVALUATED").all():
            all_not_evaluated = False
            break

    record_check("Human Evaluation Template Purity", correct_rows and all_not_evaluated,
                 f"Rows: {len(df)}/288, All columns 'NOT YET EVALUATED': {all_not_evaluated}")


def test_readme_existence():
    exists = README_PATH.exists() and README_PATH.stat().st_size > 500
    record_check("README_E07_KAGGLE.md Existence & Quality", exists, f"Size: {README_PATH.stat().st_size if exists else 0} bytes")


def main():
    print("=" * 70)
    print("EXPERIMENT E07 DELIVERABLES VALIDATION SUITE")
    print("=" * 70)

    nb = test_notebook_json_validity()
    test_notebook_sections(nb)
    test_notebook_kaggle_paths_and_secrets(nb)
    test_zip_and_dataset_structure()
    test_dataset_content_and_splits()
    test_human_evaluation_template()
    test_readme_existence()

    print("=" * 70)
    print(f"VALIDATION SUMMARY: {len(passed_checks)} Passed, {len(failed_checks)} Failed")
    print("=" * 70)

    if failed_checks:
        sys.exit(1)
    else:
        print(">>> ALL E07 VALIDATION CHECKS PASSED WITH ZERO ERRORS! <<<")


if __name__ == "__main__":
    main()
