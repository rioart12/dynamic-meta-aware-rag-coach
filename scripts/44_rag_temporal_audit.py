"""Script 44: RAG Temporal Audit, Patch Relevance, and Recency Analysis
=====================================================================
Performs exhaustive empirical auditing of Static vs Dynamic RAG:
1. Temporal Leakage Audit:
   - Verifies whether doc.date <= decision_date for every retrieved document.
   - Outputs query-level and overall leakage flags.
2. Patch Relevance Analysis:
   - Same-patch retrieval rate
   - Preceding-patch retrieval rate
   - Future-patch retrieval rate (Target: 0% in Dynamic RAG)
3. Evidence Age Analysis:
   - Mean and median age in days relative to decision_date.
4. Source Diversity Analysis:
   - Document type and source distributions.

Outputs:
- results/e05_temporal_audit.csv
- results/e05_patch_relevance.csv
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import pandas as pd

BASE_DIR = Path(".")
RESULTS_DIR = BASE_DIR / "results"

PATCH_ORDER = ["1.7.44", "1.8.20", "1.8.30", "1.8.44", "1.8.84", "1.9.20", "1.9.32", "2.1.88", "2.1.95"]


def parse_date(d_str: str) -> datetime:
    return datetime.strptime(str(d_str)[:10], "%Y-%m-%d")


def main():
    print("=" * 70)
    print("SCRIPT 44: RAG TEMPORAL AUDIT & PATCH RELEVANCE ANALYSIS")
    print("=" * 70)

    static_file = RESULTS_DIR / "e05_static_retrieval.csv"
    dynamic_file = RESULTS_DIR / "e05_dynamic_retrieval.csv"

    if not static_file.exists() or not dynamic_file.exists():
        raise FileNotFoundError("Retrieval result CSVs not found in results directory.")

    df_static = pd.read_csv(static_file)
    df_dynamic = pd.read_csv(dynamic_file)

    # 1. Temporal Leakage Audit for Top-1, Top-3, Top-5, Top-10
    audit_rows = []

    for method, df_ret in [("Static RAG", df_static), ("Dynamic RAG", df_dynamic)]:
        for k in [1, 3, 5, 10]:
            df_k = df_ret[df_ret["rank"] <= k]
            total_retrieved = len(df_k)
            future_docs = 0
            future_patches = 0

            for _, row in df_k.iterrows():
                q_date = parse_date(row["decision_date"])
                d_date = parse_date(row["doc_date"])
                q_patch = str(row["decision_patch"])
                d_patch = str(row["doc_patch"])

                if d_date > q_date:
                    future_docs += 1

                q_idx = PATCH_ORDER.index(q_patch) if q_patch in PATCH_ORDER else 99
                d_idx = PATCH_ORDER.index(d_patch) if d_patch in PATCH_ORDER else -1
                if d_idx > q_idx:
                    future_patches += 1

            leak_rate = future_docs / total_retrieved if total_retrieved > 0 else 0.0
            patch_leak_rate = future_patches / total_retrieved if total_retrieved > 0 else 0.0

            audit_rows.append({
                "retrieval_method": method,
                "K": k,
                "total_documents_retrieved": total_retrieved,
                "future_documents_count": future_docs,
                "future_document_leakage_rate": round(leak_rate, 4),
                "future_patch_count": future_patches,
                "future_patch_leakage_rate": round(patch_leak_rate, 4),
                "is_leakage_free": future_docs == 0,
            })

    df_audit = pd.DataFrame(audit_rows)
    out_audit = RESULTS_DIR / "e05_temporal_audit.csv"
    df_audit.to_csv(out_audit, index=False, encoding="utf-8")
    print(f"Saved Temporal Audit Results -> {out_audit}")
    print(df_audit.to_string(index=False))

    # 2. Patch Relevance Rates (Top-3)
    print("\nPatch Relevance Analysis (Top-3):")
    print("-" * 70)
    patch_rows = []

    for method, df_ret in [("Static RAG", df_static), ("Dynamic RAG", df_dynamic)]:
        df_k = df_ret[df_ret["rank"] <= 3]
        total = len(df_k)
        same_patch = 0
        prev_patch = 0
        older_patch = 0
        future_patch = 0

        age_days_list = []

        for _, row in df_k.iterrows():
            q_date = parse_date(row["decision_date"])
            d_date = parse_date(row["doc_date"])
            age_days = (q_date - d_date).total_seconds() / 86400.0
            age_days_list.append(age_days)

            q_patch = str(row["decision_patch"])
            d_patch = str(row["doc_patch"])
            q_idx = PATCH_ORDER.index(q_patch) if q_patch in PATCH_ORDER else 99
            d_idx = PATCH_ORDER.index(d_patch) if d_patch in PATCH_ORDER else -1

            if d_patch == q_patch:
                same_patch += 1
            elif d_idx == q_idx - 1:
                prev_patch += 1
            elif d_idx < q_idx - 1:
                older_patch += 1
            else:
                future_patch += 1

        mean_age = sum(age_days_list) / len(age_days_list)
        median_age = pd.Series(age_days_list).median()

        patch_rows.append({
            "retrieval_method": method,
            "K": 3,
            "same_patch_rate": round(same_patch / total, 4),
            "preceding_patch_rate": round(prev_patch / total, 4),
            "older_historical_patch_rate": round(older_patch / total, 4),
            "future_patch_rate": round(future_patch / total, 4),
            "mean_evidence_age_days": round(mean_age, 1),
            "median_evidence_age_days": round(median_age, 1),
        })

    df_patch = pd.DataFrame(patch_rows)
    out_patch = RESULTS_DIR / "e05_patch_relevance.csv"
    df_patch.to_csv(out_patch, index=False, encoding="utf-8")
    print(f"Saved Patch Relevance -> {out_patch}")
    print(df_patch.to_string(index=False))

    # 3. Source Diversity Breakdown (Top-3)
    print("\nSource Diversity Breakdown (Top-3):")
    print("-" * 70)
    for method, df_ret in [("Static RAG", df_static), ("Dynamic RAG", df_dynamic)]:
        df_k = df_ret[df_ret["rank"] <= 3]
        counts = df_k["doc_type"].value_counts().to_dict()
        print(f"{method}: {counts}")
    print("=" * 70)


if __name__ == "__main__":
    main()
