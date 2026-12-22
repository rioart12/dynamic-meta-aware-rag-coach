"""Dynamic Meta-Aware RAG Retrieval Engine (E08 Production)
==========================================================
Integrates Okapi BM25 with strict temporal/patch filtering and multi-factor
recency/source ranking (E05/E06 Config D).
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple
import streamlit as st

from app.config import CORPUS_DIR, DEFAULT_TOP_K, PATCH_ORDER
from app.rag.filters import filter_documents, parse_date, is_same_patch
from app.rag.ranking import (
    compute_recency_score,
    compute_patch_compatibility_score,
    compute_source_priority_score,
    compute_multifactor_score,
)
from scripts.rag_retrieval_engine import DocumentCorpus, tokenize


@st.cache_resource(show_spinner=False)
def load_rag_corpus() -> DocumentCorpus:
    """Loads and indexes the 700 JSON documents in rag_documents/."""
    if not CORPUS_DIR.exists():
        raise FileNotFoundError(f"RAG corpus directory not found: {CORPUS_DIR}")
    return DocumentCorpus(CORPUS_DIR)


def retrieve_coaching_evidence(
    query: str,
    target_patch: str,
    decision_date_str: str,
    top_k: int = DEFAULT_TOP_K,
    use_dynamic_filters: bool = True,
) -> Tuple[List[Dict[str, Any]], float]:
    """Retrieves top-K evidence documents for a given query under patch and date constraints.
    Returns (retrieved_docs, latency_sec).
    """
    t_start = time.time()
    corpus = load_rag_corpus()

    q_tokens = tokenize(query)
    dec_date = parse_date(decision_date_str)

    if use_dynamic_filters:
        candidate_ids = filter_documents(corpus.doc_ids, corpus.documents, decision_date_str, target_patch)
    else:
        # Static unconstrained baseline
        candidate_ids = list(corpus.doc_ids)

    if not candidate_ids:
        t_end = time.time()
        return [], t_end - t_start

    # Compute raw BM25
    bm25_scores = {did: corpus.bm25_score(q_tokens, did) for did in candidate_ids}
    min_bm25 = min(bm25_scores.values())
    max_bm25 = max(bm25_scores.values())
    spread = max_bm25 - min_bm25

    ranked = []
    for did in candidate_ids:
        raw_bm25 = bm25_scores[did]
        norm_lexical = (raw_bm25 - min_bm25) / (spread + 1e-6) if spread > 0 else 0.50

        if not use_dynamic_filters:
            # Static lexical rank
            final_score = raw_bm25
        else:
            # Config D multi-factor
            doc = corpus.documents[did]
            meta = doc.get("metadata", {})
            doc_date = parse_date(meta.get("date", "2020-01-01"))
            doc_patch = str(meta.get("patch", "1.0.0"))
            doc_source = str(meta.get("source_type", ""))

            recency = compute_recency_score(doc_date, dec_date)
            patch_compat = compute_patch_compatibility_score(doc_patch, target_patch)
            source_prio = compute_source_priority_score(doc_source)

            final_score = compute_multifactor_score(norm_lexical, recency, patch_compat, source_prio)

        ranked.append((did, final_score))

    ranked.sort(key=lambda x: x[1], reverse=True)

    results = []
    for rank, (did, score) in enumerate(ranked[:top_k], 1):
        doc = corpus.documents[did]
        meta = doc.get("metadata", {})
        doc_p = str(meta.get("patch", "unknown"))
        doc_d = str(meta.get("date", "unknown"))

        results.append({
            "document_id": did,
            "rank": rank,
            "score": round(score, 4),
            "title": doc.get("title", "Untitled Document"),
            "text": doc.get("text", ""),
            "patch": doc_p,
            "date": doc_d,
            "source": meta.get("source", "unknown"),
            "source_type": meta.get("source_type", "unknown"),
            "is_same_patch": doc_p == target_patch,
            "is_valid_date": doc_d <= decision_date_str,
        })

    t_end = time.time()
    return results, t_end - t_start
