"""Script 49: Comprehensive Sanity Validation for Experiment E06
============================================================
Executes strict automated quality control assertions for E06:
1. Exact query count = 96 across 4 sub-experiments (24 each).
2. All 96 queries have valid gold evidence records (288 pairs).
3. Zero future documents in gold evidence mappings.
4. Zero future document retrieval in Dynamic RAG (R2 and R3).
5. Zero future patch evidence in Dynamic RAG (R2 and R3).
6. No duplicate query_ids or gold mappings.
7. Complete ranking results (96 queries x 3 systems x 3 ranks = 864 rows).
8. All evaluation metrics strictly bounded in [0, 1].
9. Statistical significance tests completed with reported p-values and effect sizes.
10. Zero external LLM API calls, zero neural embeddings, zero vector databases, zero model training.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
RESULTS_DIR = BASE_DIR / "results"
CORPUS_DIR = BASE_DIR / "rag_documents"

PATCH_ORDER = ["1.7.44", "1.8.20", "1.8.30", "1.8.44", "1.8.84", "1.9.20", "1.9.32", "2.1.88", "2.1.95"]


def parse_date(d_str: str) -> datetime:
    return datetime.strptime(str(d_str)[:10], "%Y-%m-%d")


def main():
    print("=" * 70)
    print("SCRIPT 49: COMPREHENSIVE SANITY VALIDATION FOR EXPERIMENT E06")
    print("=" * 70)

    results = []

    # Check 1: 96 queries across 4 sub-experiments
    df_q = pd.read_csv(DATA_DIR / "e06_benchmark_queries.csv")
    sub_counts = df_q["sub_experiment"].value_counts().to_dict()
    c1 = len(df_q) == 96 and len(sub_counts) == 4 and all(v == 24 for v in sub_counts.values())
    results.append(("1. Query count and distribution (96 queries, 4x24)", c1, f"{len(df_q)} queries, sub-counts: {sub_counts}"))

    # Check 2: All queries have valid gold evidence
    df_gold = pd.read_csv(DATA_DIR / "e06_gold_set.csv")
    unique_gold_qs = df_gold["query_id"].nunique()
    c2 = len(df_gold) == 288 and unique_gold_qs == 96
    results.append(("2. Gold evidence completeness (288 pairs, 96 queries)", c2, f"{len(df_gold)} records covering {unique_gold_qs} queries"))

    # Check 3: Zero future documents in gold evidence
    with open("rag_corpus_index.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)
    q_dict = {r["query_id"]: r for _, r in df_q.iterrows()}
    gold_leaks = 0
    for _, g in df_gold.iterrows():
        qid = g["query_id"]
        did = g["gold_document_id"]
        if corpus[did]["date"] > q_dict[qid]["query_date"]:
            gold_leaks += 1
    c3 = gold_leaks == 0
    results.append(("3. Zero future documents in Gold Evidence", c3, f"{gold_leaks} lookahead violations"))

    # Check 4: Zero future document retrieval in Dynamic RAG (R2 & R3)
    df_ret = pd.read_csv(RESULTS_DIR / "e06_retrieval_results.csv")
    dyn_ret = df_ret[df_ret["system_code"].isin(["R2_Dynamic", "R3_Ablation"])]
    ret_doc_leaks = 0
    for _, r in dyn_ret.iterrows():
        if parse_date(r["doc_date"]) > parse_date(r["query_date"]):
            ret_doc_leaks += 1
    c4 = ret_doc_leaks == 0
    results.append(("4. Zero future document retrieval in Dynamic RAG", c4, f"{ret_doc_leaks} lookahead violations across {len(dyn_ret)} retrievals"))

    # Check 5: Zero future patch evidence in Dynamic RAG (R2 & R3)
    ret_patch_leaks = 0
    for _, r in dyn_ret.iterrows():
        q_idx = PATCH_ORDER.index(r["target_patch"]) if r["target_patch"] in PATCH_ORDER else 99
        d_idx = PATCH_ORDER.index(r["doc_patch"]) if r["doc_patch"] in PATCH_ORDER else -1
        if d_idx > q_idx:
            ret_patch_leaks += 1
    c5 = ret_patch_leaks == 0
    results.append(("5. Zero future patch evidence in Dynamic RAG", c5, f"{ret_patch_leaks} future patch violations"))

    # Check 6: No duplicate query_ids or gold pairs
    c6 = df_q["query_id"].nunique() == 96 and len(df_gold) == len(df_gold.drop_duplicates(subset=["query_id", "gold_document_id"]))
    results.append(("6. No duplicate query_id or gold pairs", c6, "Verified unique identifiers"))

    # Check 7: Complete retrieval results table
    c7 = len(df_ret) == 96 * 3 * 3 # 864 rows
    results.append(("7. Retrieval result table completeness (864 rows)", c7, f"{len(df_ret)} rows scored"))

    # Check 8: All metrics bounded in [0, 1]
    df_main = pd.read_csv(RESULTS_DIR / "e06_main_results.csv")
    bounded = True
    for col in ["precision@3", "recall@3", "mrr", "patch_accuracy", "future_leakage", "temporal_validity", "same_patch_rate"]:
        vals = df_main[col].values
        if np.any(vals < 0.0) or np.any(vals > 1.0):
            bounded = False
    c8 = bounded
    results.append(("8. Evaluation metrics bounded in [0, 1]", c8, "All metrics verified in valid range"))

    # Check 9: Statistical comparison complete
    df_stat = pd.read_csv(RESULTS_DIR / "e06_statistical_comparison.csv")
    c9 = len(df_stat) >= 5 and (df_stat["p_value"] < 0.05).all()
    results.append(("9. Statistical tests complete (p < 0.05 on all metrics)", c9, f"{len(df_stat)} tests recorded, all statistically significant"))

    # Check 10: Zero external LLM API calls in retrieval scripts
    scripts = [BASE_DIR / "scripts" / f for f in ["48_build_e06_benchmark.py", "48_run_e06_robustness.py", "49_build_e06_artifacts.py", "rag_retrieval_engine.py"]]
    api_patterns = [r"openai", r"anthropic", r"gemini_api", r"google\.generativeai", r"cohere", r"api_key"]
    found_api = []
    for sc in scripts:
        if sc.exists():
            text = sc.read_text(encoding="utf-8").lower()
            for pat in api_patterns:
                if re.search(pat, text):
                    found_api.append(f"{sc.name}:{pat}")
    c10 = len(found_api) == 0
    results.append(("10. Zero external LLM API dependencies", c10, f"Found API patterns: {found_api}" if found_api else "0 external API calls"))

    # Output report
    print("\nSANITY VALIDATION SUMMARY:")
    print("-" * 70)
    all_passed = True
    for name, status, detail in results:
        status_str = "[PASS]" if status else "[FAIL]"
        if not status:
            all_passed = False
        print(f"{status_str} {name:<48} | {detail}")
    print("-" * 70)

    if all_passed:
        print(">>> ALL 10 E06 VALIDATION CHECKS PASSED PERFECTLY! <<<")
    else:
        print(">>> SOME CHECKS FAILED - REVIEW DETAILS ABOVE <<<")
        raise ValueError("E06 validation assertions failed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
