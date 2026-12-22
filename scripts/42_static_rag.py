"""Script 42: Static RAG Baseline Retrieval
==========================================
Executes standard unconstrained lexical BM25 retrieval across the entire 700-document corpus.
Evaluates Top-K for K in {1, 3, 5, 10} without temporal or patch filtering.

Output:
- results/e05_static_retrieval.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

# Add repo root to sys.path
BASE_DIR = Path(".")
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.rag_retrieval_engine import DocumentCorpus, tokenize

CORPUS_DIR = BASE_DIR / "rag_documents"
QUERIES_FILE = BASE_DIR / "mlbb_dynamic_dataset" / "processed" / "rag_benchmark_queries.csv"
RESULTS_DIR = BASE_DIR / "results"


def main():
    print("=" * 70)
    print("SCRIPT 42: STATIC RAG BASELINE RETRIEVAL (BM25)")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading corpus from {CORPUS_DIR}...")
    corpus = DocumentCorpus(CORPUS_DIR)
    print(f"Loaded {len(corpus.documents)} documents. Avg doc length: {corpus.avg_doc_len:.1f} tokens.")

    df_queries = pd.read_csv(QUERIES_FILE)
    print(f"Loaded {len(df_queries)} benchmark queries.")

    retrieval_rows = []

    for _, q in df_queries.iterrows():
        qid = q["query_id"]
        q_type = q["query_type"]
        q_text = q["query_text"]
        dec_date = q["decision_date"]
        dec_patch = str(q["decision_patch"])

        # Tokenize query + target hero keywords
        q_tokens = tokenize(f"{q_text} {q.get('target_hero', '')}")

        # Compute BM25 for all documents in corpus without constraint
        scored_docs = []
        for did in corpus.doc_ids:
            score = corpus.bm25_score(q_tokens, did)
            scored_docs.append((did, score))

        # Sort descending by score
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # Take Top-10
        top_10 = scored_docs[:10]

        for rank, (did, score) in enumerate(top_10, 1):
            doc = corpus.documents[did]
            meta = doc.get("metadata", {})
            retrieval_rows.append({
                "query_id": qid,
                "query_type": q_type,
                "decision_date": dec_date,
                "decision_patch": dec_patch,
                "rank": rank,
                "document_id": did,
                "score": round(score, 4),
                "doc_type": meta.get("document_type", ""),
                "doc_patch": meta.get("patch", ""),
                "doc_date": meta.get("date", ""),
                "doc_hero": meta.get("hero", ""),
                "doc_title": doc.get("title", ""),
            })

    df_static = pd.DataFrame(retrieval_rows)
    out_csv = RESULTS_DIR / "e05_static_retrieval.csv"
    df_static.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Saved static retrieval results -> {out_csv} ({len(df_static)} rows, 24 queries x 10 ranks)")

    # Print sample top-1 retrieved documents
    print("\nSample Static RAG Top-1 Retrievals:")
    print("-" * 70)
    sample_top1 = df_static[df_static["rank"] == 1][["query_id", "decision_date", "document_id", "doc_date", "doc_patch", "score"]].head(6)
    print(sample_top1.to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    main()
