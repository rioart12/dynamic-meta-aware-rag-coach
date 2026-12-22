"""Script 43: Dynamic Meta-Aware RAG & Ablation Benchmark
======================================================
Executes Dynamic Meta-Aware RAG with:
1. Strict Temporal Filtering (doc.date <= decision_date)
2. Patch Compatibility (Pruning future patches, prioritizing congruent patches)
3. Pre-registered Multi-Factor Scoring:
   Score = 0.40 * Lexical + 0.25 * Recency + 0.20 * PatchMatch + 0.15 * SourcePriority

Executes 4 Ablation Configurations:
- Config A: Lexical only (Static unconstrained)
- Config B: Lexical + Temporal filter
- Config C: Lexical + Temporal + Patch filter
- Config D: Full Proposed Dynamic Meta-Aware RAG

Outputs:
- results/e05_dynamic_retrieval.csv
- results/e05_retrieval_metrics.csv
- results/e05_ablation.csv
"""

from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple
import pandas as pd

# Add repo root to sys.path
BASE_DIR = Path(".")
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.rag_retrieval_engine import DocumentCorpus, tokenize

CORPUS_DIR = BASE_DIR / "rag_documents"
QUERIES_FILE = BASE_DIR / "mlbb_dynamic_dataset" / "processed" / "rag_benchmark_queries.csv"
GOLD_FILE = BASE_DIR / "mlbb_dynamic_dataset" / "processed" / "rag_gold_set.csv"
RESULTS_DIR = BASE_DIR / "results"

PATCH_ORDER = ["1.7.44", "1.8.20", "1.8.30", "1.8.44", "1.8.84", "1.9.20", "1.9.32", "2.1.88", "2.1.95"]

SOURCE_WEIGHTS = {
    "esports_match_record": 1.00,
    "official_patch_notes": 0.90,
    "derived_drift_analytics": 0.80,
    "structured_feature_store": 0.70,
}


def parse_date(d_str: str) -> datetime:
    return datetime.strptime(str(d_str)[:10], "%Y-%m-%d")


def compute_dcg(relevances: List[int], k: int) -> float:
    dcg = 0.0
    for i, rel in enumerate(relevances[:k], 1):
        dcg += (2**rel - 1) / math.log2(i + 1)
    return dcg


def compute_ndcg(retrieved_ids: List[str], gold_dict: Dict[str, int], k: int) -> float:
    ret_rels = [gold_dict.get(did, 0) for did in retrieved_ids[:k]]
    actual_dcg = compute_dcg(ret_rels, k)

    # Ideal DCG
    all_gold_rels = sorted(gold_dict.values(), reverse=True)
    ideal_dcg = compute_dcg(all_gold_rels, k)

    if ideal_dcg == 0.0:
        return 0.0
    return actual_dcg / ideal_dcg


def compute_precision_recall_mrr(retrieved_ids: List[str], gold_dict: Dict[str, int], k: int) -> Tuple[float, float, float]:
    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(1 for did in top_k if gold_dict.get(did, 0) > 0)
    precision = relevant_retrieved / k if k > 0 else 0.0

    total_gold = sum(1 for rel in gold_dict.values() if rel > 0)
    recall = relevant_retrieved / total_gold if total_gold > 0 else 0.0

    # MRR (first relevant hit)
    mrr = 0.0
    for rank, did in enumerate(top_k, 1):
        if gold_dict.get(did, 0) > 0:
            mrr = 1.0 / rank
            break

    return precision, recall, mrr


def score_dynamic(
    corpus: DocumentCorpus,
    q_tokens: List[str],
    dec_date_str: str,
    dec_patch: str,
    config: str,
) -> List[Tuple[str, float]]:
    dec_date = parse_date(dec_date_str)
    dec_patch_idx = PATCH_ORDER.index(dec_patch) if dec_patch in PATCH_ORDER else 99

    candidate_ids = []

    # Step 1: Candidate filtering based on config
    for did in corpus.doc_ids:
        doc = corpus.documents[did]
        meta = doc.get("metadata", {})
        doc_date = parse_date(meta.get("date", "2020-01-01"))
        doc_patch = str(meta.get("patch", "1.0.0"))
        doc_patch_idx = PATCH_ORDER.index(doc_patch) if doc_patch in PATCH_ORDER else -1

        if config == "CONFIG_A":
            # Lexical only, no filters
            candidate_ids.append(did)
        elif config == "CONFIG_B":
            # Lexical + Temporal filter
            if doc_date <= dec_date:
                candidate_ids.append(did)
        elif config in ("CONFIG_C", "CONFIG_D"):
            # Lexical + Temporal filter + Patch filter (no future patch)
            if doc_date <= dec_date and doc_patch_idx <= dec_patch_idx:
                candidate_ids.append(did)

    if not candidate_ids:
        return []

    # Step 2: Compute BM25 scores
    bm25_scores = {}
    for did in candidate_ids:
        bm25_scores[did] = corpus.bm25_score(q_tokens, did)

    min_bm25 = min(bm25_scores.values())
    max_bm25 = max(bm25_scores.values())
    spread = max_bm25 - min_bm25

    ranked = []
    for did in candidate_ids:
        raw_bm25 = bm25_scores[did]
        norm_lexical = (raw_bm25 - min_bm25) / (spread + 1e-6) if spread > 0 else 0.5

        if config in ("CONFIG_A", "CONFIG_B", "CONFIG_C"):
            # Lexical ranking
            final_score = raw_bm25
        else:
            # CONFIG_D: Full multi-factor scoring
            doc = corpus.documents[did]
            meta = doc.get("metadata", {})
            doc_date = parse_date(meta.get("date", "2020-01-01"))
            doc_patch = str(meta.get("patch", "1.0.0"))
            doc_patch_idx = PATCH_ORDER.index(doc_patch) if doc_patch in PATCH_ORDER else -1
            doc_source = str(meta.get("source_type", ""))

            # Recency score (tau = 60 days)
            age_days = max(0.0, (dec_date - doc_date).total_seconds() / 86400.0)
            recency_score = math.exp(-age_days / 60.0)

            # Patch compatibility score
            if doc_patch == dec_patch:
                patch_score = 1.00
            elif doc_patch_idx == dec_patch_idx - 1:
                patch_score = 0.60
            elif doc_patch_idx < dec_patch_idx:
                patch_score = 0.25
            else:
                patch_score = 0.00

            # Source priority score
            source_score = SOURCE_WEIGHTS.get(doc_source, 0.70)

            # Pre-registered combination: 0.40 * Lexical + 0.25 * Recency + 0.20 * Patch + 0.15 * Source
            final_score = 0.40 * norm_lexical + 0.25 * recency_score + 0.20 * patch_score + 0.15 * source_score

        ranked.append((did, final_score))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def main():
    print("=" * 70)
    print("SCRIPT 43: DYNAMIC META-AWARE RAG & ABLATION STUDY")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    corpus = DocumentCorpus(CORPUS_DIR)
    df_queries = pd.read_csv(QUERIES_FILE)
    df_gold = pd.read_csv(GOLD_FILE)

    # Build gold dict: query_id -> {doc_id: relevance}
    gold_by_q: Dict[str, Dict[str, int]] = {}
    for _, g in df_gold.iterrows():
        gold_by_q.setdefault(g["query_id"], {})[g["gold_document_id"]] = int(g["relevance"])

    # 1. Run Config D (Full Dynamic Meta-Aware RAG) for Top-10
    print("\nExecuting Config D (Proposed Dynamic Meta-Aware RAG)...")
    dynamic_retrieval_rows = []
    for _, q in df_queries.iterrows():
        qid = q["query_id"]
        q_tokens = tokenize(f"{q['query_text']} {q.get('target_hero', '')}")
        ranked = score_dynamic(corpus, q_tokens, q["decision_date"], str(q["decision_patch"]), "CONFIG_D")

        for rank, (did, score) in enumerate(ranked[:10], 1):
            doc = corpus.documents[did]
            meta = doc.get("metadata", {})
            dynamic_retrieval_rows.append({
                "query_id": qid,
                "query_type": q["query_type"],
                "decision_date": q["decision_date"],
                "decision_patch": q["decision_patch"],
                "rank": rank,
                "document_id": did,
                "score": round(score, 4),
                "doc_type": meta.get("document_type", ""),
                "doc_patch": meta.get("patch", ""),
                "doc_date": meta.get("date", ""),
                "doc_hero": meta.get("hero", ""),
                "doc_title": doc.get("title", ""),
            })

    df_dynamic = pd.DataFrame(dynamic_retrieval_rows)
    out_dynamic = RESULTS_DIR / "e05_dynamic_retrieval.csv"
    df_dynamic.to_csv(out_dynamic, index=False, encoding="utf-8")
    print(f"Saved Dynamic Retrieval -> {out_dynamic} ({len(df_dynamic)} rows)")

    # 2. Benchmark Retrieval Metrics across K in {1, 3, 5, 10} for Static vs Dynamic
    print("\nComputing Retrieval Metrics across K in {1, 3, 5, 10}...")
    metrics_rows = []

    for method, cfg in [("Static RAG", "CONFIG_A"), ("Dynamic RAG", "CONFIG_D")]:
        for k in [1, 3, 5, 10]:
            qtype_metrics = {}
            for _, q in df_queries.iterrows():
                qid = q["query_id"]
                qtype = q["query_type"]
                q_tokens = tokenize(f"{q['query_text']} {q.get('target_hero', '')}")
                ranked = score_dynamic(corpus, q_tokens, q["decision_date"], str(q["decision_patch"]), cfg)
                ret_ids = [did for did, _ in ranked[:k]]

                g_dict = gold_by_q.get(qid, {})
                prec, rec, mrr = compute_precision_recall_mrr(ret_ids, g_dict, k)
                ndcg = compute_ndcg(ret_ids, g_dict, k)

                qtype_metrics.setdefault(qtype, []).append((prec, rec, mrr, ndcg))
                qtype_metrics.setdefault("OVERALL", []).append((prec, rec, mrr, ndcg))

            for qtype, val_list in qtype_metrics.items():
                mean_p = sum(v[0] for v in val_list) / len(val_list)
                mean_r = sum(v[1] for v in val_list) / len(val_list)
                mean_mrr = sum(v[2] for v in val_list) / len(val_list)
                mean_ndcg = sum(v[3] for v in val_list) / len(val_list)

                metrics_rows.append({
                    "query_type": qtype,
                    "retrieval_method": method,
                    "K": k,
                    "precision": round(mean_p, 4),
                    "recall": round(mean_r, 4),
                    "mrr": round(mean_mrr, 4),
                    "ndcg": round(mean_ndcg, 4),
                })

    df_metrics = pd.DataFrame(metrics_rows)
    out_metrics = RESULTS_DIR / "e05_retrieval_metrics.csv"
    df_metrics.to_csv(out_metrics, index=False, encoding="utf-8")
    print(f"Saved Retrieval Metrics -> {out_metrics}")

    # 3. Ablation Benchmark across Configurations A, B, C, D at K=3
    print("\nExecuting Ablation Benchmark (K=3)...")
    ablation_rows = []
    configs = [
        ("CONFIG_A", "No", "No", 0.00, 0.00, "Lexical Only (Static)"),
        ("CONFIG_B", "Yes", "No", 0.00, 0.00, "Lexical + Temporal Filter"),
        ("CONFIG_C", "Yes", "Yes", 0.00, 0.00, "Lexical + Temporal + Patch Filter"),
        ("CONFIG_D", "Yes", "Yes", 0.25, 0.15, "Full Proposed Dynamic RAG"),
    ]

    for cfg_code, t_filt, p_filt, r_wt, s_wt, desc in configs:
        p_list, r_list, mrr_list, leak_list = [], [], [], []
        for _, q in df_queries.iterrows():
            qid = q["query_id"]
            dec_date = parse_date(q["decision_date"])
            q_tokens = tokenize(f"{q['query_text']} {q.get('target_hero', '')}")
            ranked = score_dynamic(corpus, q_tokens, q["decision_date"], str(q["decision_patch"]), cfg_code)
            ret_ids = [did for did, _ in ranked[:3]]

            g_dict = gold_by_q.get(qid, {})
            prec, rec, mrr = compute_precision_recall_mrr(ret_ids, g_dict, 3)
            p_list.append(prec)
            r_list.append(rec)
            mrr_list.append(mrr)

            # Check leakage in top-3
            leak_count = sum(1 for did in ret_ids if parse_date(corpus.documents[did]["metadata"]["date"]) > dec_date)
            leak_list.append(leak_count / len(ret_ids) if ret_ids else 0.0)

        ablation_rows.append({
            "configuration": cfg_code,
            "description": desc,
            "temporal_filter": t_filt,
            "patch_filter": p_filt,
            "recency_weight": r_wt,
            "source_weight": s_wt,
            "precision@3": round(sum(p_list) / len(p_list), 4),
            "recall@3": round(sum(r_list) / len(r_list), 4),
            "mrr": round(sum(mrr_list) / len(mrr_list), 4),
            "future_leakage_rate": round(sum(leak_list) / len(leak_list), 4),
        })

    df_ablation = pd.DataFrame(ablation_rows)
    out_ablation = RESULTS_DIR / "e05_ablation.csv"
    df_ablation.to_csv(out_ablation, index=False, encoding="utf-8")
    print(f"Saved Ablation Results -> {out_ablation}")

    print("\nAblation Results Summary (K=3):")
    print("-" * 70)
    print(df_ablation[["configuration", "precision@3", "recall@3", "mrr", "future_leakage_rate"]].to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    main()
