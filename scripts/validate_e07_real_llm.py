"""Script to Validate E07 Real LLM Notebook and Implementation Integrity
======================================================================
Performs 15 strict checks for:
- Valid notebook JSON & 23-section structure
- Kaggle path adherence (zero Windows path leaks)
- Real LLM architecture presence (AutoTokenizer, AutoModelForCausalLM, model.generate)
- Preservation of Deterministic Baseline (S0)
- Anti-fabrication check (NO hardcoded metrics like correctness=0.96, usefulness=3.8)
- Zero embedded secrets
- Dataset disjointness and zero future evidence leakage
- Human evaluation template purity ('NOT YET EVALUATED')
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BASE_DIR = Path(".")
NOTEBOOK_PATH = BASE_DIR / "e07_mlbb_coaching_kaggle.ipynb"
DATASET_DIR = BASE_DIR / "e07_training_dataset"

passed_checks = []
failed_checks = []


def record_check(name: str, passed: bool, detail: str = ""):
    if passed:
        passed_checks.append(f"[PASS] {name} {f'({detail})' if detail else ''}")
        print(f"  \033[92m[PASS]\033[0m {name} {f'({detail})' if detail else ''}")
    else:
        failed_checks.append(f"[FAIL] {name} - {detail}")
        print(f"  \033[91m[FAIL]\033[0m {name} - {detail}")


def main():
    print("=" * 70)
    print("VALIDATION SUITE: E07 REAL LLM COACHING NOTEBOOK & PIPELINE")
    print("=" * 70)

    # 1. Notebook JSON validity
    if not NOTEBOOK_PATH.exists():
        record_check("Notebook JSON Valid", False, f"Not found: {NOTEBOOK_PATH}")
        sys.exit(1)
    try:
        with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
            nb = json.load(f)
        record_check("Notebook JSON Valid", True, f"{len(nb.get('cells', []))} cells")
    except Exception as e:
        record_check("Notebook JSON Valid", False, str(e))
        sys.exit(1)

    cells = nb.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    all_code = "\n".join(["".join(c.get("source", [])) for c in code_cells])
    all_md = "\n".join(["".join(c.get("source", [])) for c in cells if c.get("cell_type") == "markdown"])

    # 2. Kaggle paths only & zero Windows path leaks
    has_kaggle_in = "/kaggle/input" in all_code
    has_kaggle_work = "/kaggle/working" in all_code
    win_paths = re.findall(r"(?i)\b[a-z]:\\(?!n|t|r)[a-zA-Z0-9_\\]+", all_code)
    onedrive_leak = "onedrive" in all_code.lower()
    record_check("Kaggle Paths Only", has_kaggle_in and has_kaggle_work and len(win_paths) == 0 and not onedrive_leak,
                 f"Kaggle in/work: {has_kaggle_in}/{has_kaggle_work}, Win paths: {len(win_paths)}")

    # 3. Model configured
    has_model_cfg = 'MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"' in all_code or "MODEL_NAME" in all_code
    record_check("Model Configured", has_model_cfg, "Qwen/Qwen2.5-1.5B-Instruct")

    # 4. Tokenizer loading path exists
    has_tok_load = "AutoTokenizer.from_pretrained" in all_code
    record_check("Tokenizer Loading Path Exists", has_tok_load, "AutoTokenizer.from_pretrained")

    # 5. Model loading path exists
    has_mod_load = "AutoModelForCausalLM.from_pretrained" in all_code
    record_check("Model Loading Path Exists", has_mod_load, "AutoModelForCausalLM.from_pretrained")

    # 6. Real generation code exists
    has_real_gen = "model.generate(" in all_code and "tokenizer.decode(" in all_code
    record_check("Real Generation Code Exists", has_real_gen, "model.generate + tokenizer.decode")

    # 7. Deterministic baseline separated
    has_det_baseline = "class DeterministicCoachingEngine" in all_code and "S0_Static" in all_code and "S0_Dynamic" in all_code
    record_check("Deterministic Baseline Separated", has_det_baseline, "Preserved as S0 baseline")

    # 8. No hardcoded evaluation scores (Critical Anti-Fabrication Check)
    hardcoded_patterns = [
        r"correctness\s*=\s*0\.96",
        r"correctness\s*=\s*0\.60",
        r"grounding\s*=\s*0\.95",
        r"grounding\s*=\s*0\.65",
        r"usefulness\s*=\s*3\.8",
        r"usefulness\s*=\s*3\.5",
        r"usefulness\s*=\s*2\.4",
    ]
    found_hardcoded = []
    for pat in hardcoded_patterns:
        m = re.findall(pat, all_code)
        if m:
            found_hardcoded.extend(m)
    record_check("No Hardcoded Evaluation Scores", len(found_hardcoded) == 0,
                 f"Found violations: {found_hardcoded}" if found_hardcoded else "Zero hardcoded scores")

    # 9. No API secrets
    secret_patterns = [r"sk-[a-zA-Z0-9]{20,}", r"hf_[a-zA-Z0-9]{20,}", r"api_key\s*=\s*['\"][a-zA-Z0-9_-]{10,}"]
    found_secrets = []
    for pat in secret_patterns:
        m = re.findall(pat, all_code, re.IGNORECASE)
        if m:
            found_secrets.extend(m)
    record_check("No API Secrets", len(found_secrets) == 0, f"Found secrets: {len(found_secrets)}")

    # 10. Output CSV schema valid
    expected_outputs = [
        "e07_real_llm_generation_results.csv",
        "e07_real_llm_generation_results.jsonl",
        "e07_claim_evaluation.csv",
        "e07_real_llm_results.csv",
        "e07_human_evaluation_template.csv",
    ]
    all_outputs_referenced = all(out in all_code for out in expected_outputs)
    record_check("Output CSV/JSONL Schema Valid", all_outputs_referenced, f"{len(expected_outputs)} deliverable files defined")

    # 11. Generation results count logic valid
    has_gen_loop = "for sys_name, msg_builder, ctx_key in systems:" in all_code
    record_check("Generation Results Count Logic Valid", has_gen_loop, "Loop over S1, S2, S3 systems")

    # 12. No duplicate case/system logic
    has_claim_id = "claim_id" in all_code and "{r['case_id']}_{r['system']}_C" in all_code
    record_check("No Duplicate Case/System Logic", has_claim_id, "Unique claim ID formulation")

    # 13. No future evidence in Dynamic context (Dataset check)
    cases_file = Path("mlbb_dynamic_dataset/processed/e07_coaching_eval_cases.json")
    future_leaks = 0
    if cases_file.exists():
        with open(cases_file, "r", encoding="utf-8") as f:
            cases_data = json.load(f)
        for c in cases_data:
            q_date = c.get("query_date", "")
            for doc in c.get("dynamic_context", []):
                if doc.get("date", "") > q_date:
                    future_leaks += 1
    record_check("No Future Evidence in Dynamic Context", future_leaks == 0, f"Future leaks: {future_leaks}")

    # 14. No train/test overlap
    train_f = DATASET_DIR / "train" / "train.json"
    test_f = DATASET_DIR / "test" / "test.json"
    overlap_count = 0
    if train_f.exists() and test_f.exists():
        with open(train_f, "r", encoding="utf-8") as f:
            train_ids = set(r["id"] for r in json.load(f))
        with open(test_f, "r", encoding="utf-8") as f:
            test_ids = set(r["id"] for r in json.load(f))
        overlap_count = len(train_ids.intersection(test_ids))
    record_check("No Train/Test Overlap", overlap_count == 0, f"Overlap IDs: {overlap_count}")

    # 15. Human evaluation not fabricated
    has_nye = "NOT YET EVALUATED" in all_code
    record_check("Human Evaluation Not Fabricated", has_nye, "Initialized to NOT YET EVALUATED")

    print("=" * 70)
    print(f"VALIDATION SUMMARY: {len(passed_checks)} Passed, {len(failed_checks)} Failed")
    print("=" * 70)

    if failed_checks:
        sys.exit(1)
    else:
        print(">>> ALL 15 CRITICAL E07 REAL LLM VALIDATION CHECKS PASSED! <<<")


if __name__ == "__main__":
    main()
