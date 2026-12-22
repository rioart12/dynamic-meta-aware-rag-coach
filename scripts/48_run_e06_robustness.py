"""Script 48: Run E06 Robustness & Generalization Benchmark
=========================================================
Executes:
1. R1: Static RAG (Baseline B unconstrained BM25)
2. R2: Dynamic Meta-Aware RAG (Proposed E05 Config D: BM25 + Temporal + Patch + Weights)
3. R3: Dynamic Ablation / No Weighting (E05 Config C: BM25 + Temporal + Patch)

Across all 96 stress queries:
- E06-A (Patch Shift)
- E06-B (Temporal Conflict)
- E06-C (Terminology Drift)
- E06-D (Hard Negative Retrieval)

Calculates:
- Precision@3, Recall@3, MRR
- Patch Accuracy (Top-1 in target patch)
- Future Leakage & Temporal Validity
- Same Patch Retrieval Rate
- Robustness Drop relative to E05 baseline
- Paired Statistical Significance (Wilcoxon signed-rank test, alpha=0.05)

Outputs:
- results/e06_retrieval_results.csv
- results/e06_main_results.csv
- results/e06_subexperiment_breakdown.csv
- results/e06_statistical_comparison.csv
"""

from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple
import pandas as pd
import numpy as np

try:
    from scipy.stats import wilcoxon, ttest_rel
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# Add repo root to sys.path
BASE_DIR = Path(".")
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.rag_retrieval_engine import DocumentCorpus, tokenize

CORPUS_DIR = BASE_DIR / "rag_documents"
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
RESULTS_DIR = BASE_DIR / "results"

PATCH_ORDER = ["1.7.44", "1.8.20", "1.8.30", "1.8.44", "1.8.84", "1.9.20", "1.9.32", "2.1.88", "2.1.95"]

SOURCE_WEIGHTS = {
    "esports_match_record": 1.00,
    "official_patch_notes": 0.90,
    "derived_drift_analytics": 0.80,
    "structured_feature_store": 0.70,
}

# E05 Normal baseline overall metrics (for Robustness Drop calculation)
E05_BASELINE = {
    "R1_Static": {"precision@3": 0.1667, "recall@3": 0.1667, "mrr": 0.3403},
    "R2_Dynamic": {"precision@3": 0.2083, "recall@3": 0.2083, "mrr": 0.3472},
    "R3_Ablation": {"precision@3": 0.1944, "recall@3": 0.1944, "mrr": 0.3681},
}


def parse_date(d_str: str) -> datetime:
    return datetime.strptime(str(d_str)[:10], "%Y-%m-%d")


def compute_metrics(retrieved_ids: List[str], gold_dict: Dict[str, int], k: int = 3) -> Tuple[float, float, float]:
    top_k = retrieved_ids[:k]
    relevant_hits = sum(1 for did in top_k if gold_dict.get(did, 0) > 0)
    precision = relevant_hits / k if k > 0 else 0.0

    total_gold = sum(1 for rel in gold_dict.values() if rel > 0)
    recall = relevant_hits / total_gold if total_gold > 0 else 0.0

    mrr = 0.0
    for rank, did in enumerate(top_k, 1):
        if gold_dict.get(did, 0) > 0:
            mrr = 1.0 / rank
            break

    return precision, recall, mrr


def retrieve_system(
    corpus: DocumentCorpus,
    q_tokens: List[str],
    q_date_str: str,
    target_patch: str,
    system_code: str, # "R1_Static", "R2_Dynamic", "R3_Ablation"
) -> List[Tuple[str, float]]:
    q_date = parse_date(q_date_str)
    target_patch_idx = PATCH_ORDER.index(target_patch) if target_patch in PATCH_ORDER else 99

    candidate_ids = []

    for did in corpus.doc_ids:
        doc = corpus.documents[did]
        meta = doc.get("metadata", {})
        doc_date = parse_date(meta.get("date", "2020-01-01"))
        doc_patch = str(meta.get("patch", "1.0.0"))
        doc_patch_idx = PATCH_ORDER.index(doc_patch) if doc_patch in PATCH_ORDER else -1

        if system_code == "R1_Static":
            # Unconstrained lexical search
            candidate_ids.append(did)
        elif system_code in ("R2_Dynamic", "R3_Ablation"):
            # Strict Temporal Filter & Patch Filter (no future date, no future patch)
            if doc_date <= q_date and doc_patch_idx <= target_patch_idx:
                candidate_ids.append(did)

    if not candidate_ids:
        return []

    # Compute BM25
    bm25_scores = {did: corpus.bm25_score(q_tokens, did) for did in candidate_ids}
    min_bm25 = min(bm25_scores.values())
    max_bm25 = max(bm25_scores.values())
    spread = max_bm25 - min_bm25

    ranked = []
    for did in candidate_ids:
        raw_bm25 = bm25_scores[did]
        norm_lexical = (raw_bm25 - min_bm25) / (spread + 1e-6) if spread > 0 else 0.5

        if system_code in ("R1_Static", "R3_Ablation"):
            final_score = raw_bm25
        elif system_code == "R2_Dynamic":
            doc = corpus.documents[did]
            meta = doc.get("metadata", {})
            doc_date = parse_date(meta.get("date", "2020-01-01"))
            doc_patch = str(meta.get("patch", "1.0.0"))
            doc_patch_idx = PATCH_ORDER.index(doc_patch) if doc_patch in PATCH_ORDER else -1
            doc_source = str(meta.get("source_type", ""))

            # Recency score (tau = 60 days)
            age_days = max(0.0, (q_date - doc_date).total_seconds() / 86400.0)
            recency_score = math.exp(-age_days / 60.0)

            # Patch compatibility score
            if doc_patch == target_patch:
                patch_score = 1.00
            elif doc_patch_idx == target_patch_idx - 1:
                patch_score = 0.60
            elif doc_patch_idx < target_patch_idx:
                patch_score = 0.25
            else:
                patch_score = 0.00

            # Source priority score
            source_score = SOURCE_WEIGHTS.get(doc_source, 0.70)

            # E05 Pre-registered weight combination: 0.40 * Lexical + 0.25 * Recency + 0.20 * Patch + 0.15 * Source
            final_score = 0.40 * norm_lexical + 0.25 * recency_score + 0.20 * patch_score + 0.15 * source_score

        ranked.append((did, final_score))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def run_e06_experiments():
    print("=" * 70)
    print("SCRIPT 48: RUN E06 ROBUSTNESS & GENERALIZATION BENCHMARK")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    corpus = DocumentCorpus(CORPUS_DIR)
    df_queries = pd.read_csv(DATA_DIR / "e06_benchmark_queries.csv")
    df_gold = pd.read_csv(DATA_DIR / "e06_gold_set.csv")

    gold_by_q: Dict[str, Dict[str, int]] = {}
    for _, g in df_gold.iterrows():
        gold_by_q.setdefault(g["query_id"], {})[g["gold_document_id"]] = int(g["relevance"])

    systems = [
        ("R1_Static", "Static RAG"),
        ("R2_Dynamic", "Dynamic Meta-Aware RAG"),
        ("R3_Ablation", "Dynamic Ablation (No Weighting)"),
    ]

    all_retrievals = []
    query_eval_records = []

    print(f"Executing retrieval for {len(df_queries)} queries across 3 systems...")

    for sys_code, sys_name in systems:
        for _, q in df_queries.iterrows():
            qid = q["query_id"]
            sub_exp = q["sub_experiment"]
            q_type = q["query_type"]
            q_date_str = q["query_date"]
            target_patch = str(q["target_patch"])
            q_date = parse_date(q_date_str)

            q_tokens = tokenize(f"{q['query_text']} {q.get('target_hero', '')}")
            ranked = retrieve_system(corpus, q_tokens, q_date_str, target_patch, sys_code)
            top_3 = ranked[:3]
            ret_ids = [did for did, _ in top_3]

            # Save detailed retrieval rows
            for rank, (did, score) in enumerate(top_3, 1):
                doc = corpus.documents[did]
                meta = doc.get("metadata", {})
                all_retrievals.append({
                    "system_code": sys_code,
                    "system_name": sys_name,
                    "sub_experiment": sub_exp,
                    "query_id": qid,
                    "query_type": q_type,
                    "query_date": q_date_str,
                    "target_patch": target_patch,
                    "rank": rank,
                    "document_id": did,
                    "score": round(score, 4),
                    "doc_patch": meta.get("patch", ""),
                    "doc_date": meta.get("date", ""),
                    "doc_type": meta.get("document_type", ""),
                    "doc_title": doc.get("title", ""),
                })

            # Calculate metrics
            g_dict = gold_by_q.get(qid, {})
            prec, rec, mrr = compute_metrics(ret_ids, g_dict, k=3)

            # Top-1 Patch Accuracy
            top1_patch = corpus.documents[ret_ids[0]]["metadata"]["patch"] if ret_ids else ""
            patch_acc = 1.0 if top1_patch == target_patch else 0.0

            # Future Leakage (Top-3)
            leak_count = sum(1 for did in ret_ids if parse_date(corpus.documents[did]["metadata"]["date"]) > q_date)
            future_leak = leak_count / len(ret_ids) if ret_ids else 0.0
            temp_validity = 1.0 - future_leak

            # Same Patch Retrieval Rate (Top-3)
            same_patch_count = sum(1 for did in ret_ids if str(corpus.documents[did]["metadata"]["patch"]) == target_patch)
            same_patch_rate = same_patch_count / len(ret_ids) if ret_ids else 0.0

            query_eval_records.append({
                "system_code": sys_code,
                "system_name": sys_name,
                "sub_experiment": sub_exp,
                "query_id": qid,
                "query_type": q_type,
                "precision@3": prec,
                "recall@3": rec,
                "mrr": mrr,
                "patch_accuracy": patch_acc,
                "future_leakage": future_leak,
                "temporal_validity": temp_validity,
                "same_patch_rate": same_patch_rate,
            })

    # Save detailed retrieval results
    df_all_ret = pd.DataFrame(all_retrievals)
    df_all_ret.to_csv(RESULTS_DIR / "e06_retrieval_results.csv", index=False, encoding="utf-8")
    print(f"Saved detailed retrieval results -> {RESULTS_DIR / 'e06_retrieval_results.csv'}")

    df_eval = pd.DataFrame(query_eval_records)

    # 1. Main Overall Summary Table
    main_rows = []
    for sys_code, sys_name in systems:
        sub_df = df_eval[df_eval["system_code"] == sys_code]
        p3 = sub_df["precision@3"].mean()
        r3 = sub_df["recall@3"].mean()
        mrr = sub_df["mrr"].mean()
        patch_acc = sub_df["patch_accuracy"].mean()
        f_leak = sub_df["future_leakage"].mean()
        t_val = sub_df["temporal_validity"].mean()
        same_p = sub_df["same_patch_rate"].mean()

        # Robustness Drop relative to E05 baseline
        e05_p3 = E05_BASELINE[sys_code]["precision@3"]
        e05_r3 = E05_BASELINE[sys_code]["recall@3"]
        e05_mrr = E05_BASELINE[sys_code]["mrr"]

        drop_p3 = e05_p3 - p3
        drop_r3 = e05_r3 - r3
        drop_mrr = e05_mrr - mrr
        avg_drop = (drop_p3 + drop_r3 + drop_mrr) / 3.0

        main_rows.append({
            "system_code": sys_code,
            "system_name": sys_name,
            "precision@3": round(p3, 4),
            "recall@3": round(r3, 4),
            "mrr": round(mrr, 4),
            "patch_accuracy": round(patch_acc, 4),
            "future_leakage": round(f_leak, 4),
            "temporal_validity": round(t_val, 4),
            "same_patch_rate": round(same_p, 4),
            "robustness_drop_p3": round(drop_p3, 4),
            "robustness_drop_recall": round(drop_r3, 4),
            "robustness_drop_mrr": round(drop_mrr, 4),
            "avg_robustness_drop": round(avg_drop, 4),
        })

    df_main = pd.DataFrame(main_rows)
    out_main = RESULTS_DIR / "e06_main_results.csv"
    df_main.to_csv(out_main, index=False, encoding="utf-8")
    print(f"Saved Main Results -> {out_main}")

    # 2. Sub-experiment Breakdown Table
    sub_rows = []
    sub_exps = ["E06-A_Patch_Shift", "E06-B_Temporal_Conflict", "E06-C_Terminology_Drift", "E06-D_Hard_Negative"]
    for sub_exp in sub_exps:
        for sys_code, sys_name in systems:
            sub_df = df_eval[(df_eval["sub_experiment"] == sub_exp) & (df_eval["system_code"] == sys_code)]
            p3 = sub_df["precision@3"].mean()
            r3 = sub_df["recall@3"].mean()
            mrr = sub_df["mrr"].mean()
            patch_acc = sub_df["patch_accuracy"].mean()
            f_leak = sub_df["future_leakage"].mean()
            t_val = sub_df["temporal_validity"].mean()
            same_p = sub_df["same_patch_rate"].mean()

            sub_rows.append({
                "sub_experiment": sub_exp,
                "system_code": sys_code,
                "system_name": sys_name,
                "precision@3": round(p3, 4),
                "recall@3": round(r3, 4),
                "mrr": round(mrr, 4),
                "patch_accuracy": round(patch_acc, 4),
                "future_leakage": round(f_leak, 4),
                "temporal_validity": round(t_val, 4),
                "same_patch_rate": round(same_p, 4),
            })

    df_sub = pd.DataFrame(sub_rows)
    out_sub = RESULTS_DIR / "e06_subexperiment_breakdown.csv"
    df_sub.to_csv(out_sub, index=False, encoding="utf-8")
    print(f"Saved Sub-experiment Breakdown -> {out_sub}")

    # 3. Statistical Comparison (Wilcoxon Signed-Rank Test)
    stat_rows = []
    r1_df = df_eval[df_eval["system_code"] == "R1_Static"].sort_values("query_id")
    r2_df = df_eval[df_eval["system_code"] == "R2_Dynamic"].sort_values("query_id")
    r3_df = df_eval[df_eval["system_code"] == "R3_Ablation"].sort_values("query_id")

    metrics_to_test = ["precision@3", "recall@3", "mrr", "patch_accuracy", "temporal_validity"]

    for m in metrics_to_test:
        v1 = r1_df[m].values
        v2 = r2_df[m].values
        diff = v2 - v1
        mean_diff = float(np.mean(diff))

        # Check if identical
        if np.all(diff == 0):
            stat_val, p_val = 0.0, 1.0
        else:
            try:
                res = wilcoxon(v2, v1, alternative="greater")
                stat_val, p_val = float(res.statistic), float(res.pvalue)
            except Exception:
                stat_val, p_val = 0.0, 1.0

        # Effect size (Cohen's d)
        std_diff = float(np.std(diff))
        cohens_d = mean_diff / (std_diff + 1e-6) if std_diff > 0 else 0.0

        stat_rows.append({
            "comparison": "R2_Dynamic vs R1_Static",
            "metric": m,
            "r1_static_mean": round(float(np.mean(v1)), 4),
            "r2_dynamic_mean": round(float(np.mean(v2)), 4),
            "mean_difference": round(mean_diff, 4),
            "wilcoxon_stat": round(stat_val, 4),
            "p_value": p_val,
            "significant_at_alpha_0_05": p_val < 0.05,
            "cohens_d": round(cohens_d, 4),
        })

    df_stat = pd.DataFrame(stat_rows)
    out_stat = RESULTS_DIR / "e06_statistical_comparison.csv"
    df_stat.to_csv(out_stat, index=False, encoding="utf-8")
    print(f"Saved Statistical Comparison -> {out_stat}")

    print("\n" + "=" * 70)
    print("E06 OVERALL RESULTS SUMMARY:")
    print("-" * 70)
    print(df_main[["system_name", "precision@3", "recall@3", "mrr", "patch_accuracy", "future_leakage", "temporal_validity", "same_patch_rate", "avg_robustness_drop"]].to_string(index=False))
    print("\nSUB-EXPERIMENT BREAKDOWN:")
    print("-" * 70)
    print(df_sub[["sub_experiment", "system_name", "precision@3", "patch_accuracy", "future_leakage"]].to_string(index=False))
    print("\nSTATISTICAL SIGNIFICANCE (R2 Dynamic vs R1 Static):")
    print("-" * 70)
    print(df_stat[["metric", "mean_difference", "p_value", "significant_at_alpha_0_05", "cohens_d"]].to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    run_e06_experiments()
