"""Tahap 11: RAG Temporal Evaluation Protocol & Benchmark Cases
==============================================================
Merancang protokol evaluasi kuantitatif untuk patch-aware RAG:
- 6 Kategori Query: Draft recommendation, Counter recommendation, Lane matchup,
  Team composition, Patch adaptation, Meta change explanation.
- Constraint mutlak bebas kebocoran: document_date <= decision_date dan kompatibilitas patch.
- Menghasilkan gold standard query dataset untuk mengukur Precision@K, Recall@K, dan MRR.

PENTING: DILARANG MEMBUAT EMBEDDING ATAU VECTOR DATABASE.
Output: mlbb_dynamic_dataset/processed/rag_evaluation_cases.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd

# ============================================================
# PATHS & SETUP
# ============================================================
BASE_DIR = Path(".")
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("RAGEvaluationProtocol")

RAG_BENCHMARK_CASES = [
    {
        "query_id": "RAG-Q01-DRAFT-REC",
        "query_type": "Draft Recommendation",
        "decision_date": "2023-12-15",
        "decision_patch": "1.8.44",
        "query_text": "Rekomendasi roamer tier-S untuk melawan Nolan jungle pada fase kedua draft M5",
        "target_hero": "Nolan",
        "gold_evidence_documents": "hero_nolan;pro_match_m5_knockout;meta_drift_nolan",
        "allowed_document_range": "date <= 2023-12-15 AND patch IN ['1.8.30', '1.8.44']",
        "prohibited_document_keywords": "2026;2.1.88;2.1.95;revamp_suyou",
    },
    {
        "query_id": "RAG-Q02-COUNTER-PICK",
        "query_type": "Counter Recommendation",
        "decision_date": "2023-12-17",
        "decision_patch": "1.8.44",
        "query_text": "Hero gold lane yang efektif meng-counter Claude dan memiliki burst damage fisik",
        "target_hero": "Claude",
        "gold_evidence_documents": "hero_claude;hero_brody;hero_bruno;meta_drift_claude",
        "allowed_document_range": "date <= 2023-12-17 AND patch IN ['1.8.30', '1.8.44']",
        "prohibited_document_keywords": "2026;2.1.88;2.1.95",
    },
    {
        "query_id": "RAG-Q03-LANE-MATCHUP",
        "query_type": "Lane Matchup",
        "decision_date": "2023-10-15",
        "decision_patch": "1.8.20",
        "query_text": "Analisis duel EXP Lane antara Terizla vs Yu Zhong pada wave level 1-4",
        "target_hero": "Terizla;Yu Zhong",
        "gold_evidence_documents": "hero_terizla;hero_yu_zhong;patch_1_8_30",
        "allowed_document_range": "date <= 2023-10-15 AND patch IN ['1.7.44', '1.8.20']",
        "prohibited_document_keywords": "2024;2026;m5_knockout;m6_knockout",
    },
    {
        "query_id": "RAG-Q04-TEAM-COMPOSITION",
        "query_type": "Team Composition",
        "decision_date": "2024-06-09",
        "decision_patch": "1.8.84",
        "query_text": "Sinergi healer composition dengan Estes roamer dan Barats tank jungler di MPL S13",
        "target_hero": "Estes;Barats",
        "gold_evidence_documents": "hero_estes;hero_barats;pro_match_mpl_s13",
        "allowed_document_range": "date <= 2024-06-09 AND patch IN ['1.8.44', '1.8.84']",
        "prohibited_document_keywords": "2026;2.1.88;2.1.95;m6_knockout",
    },
    {
        "query_id": "RAG-Q05-PATCH-ADAPTATION",
        "query_type": "Patch Adaptation",
        "decision_date": "2026-08-05",
        "decision_patch": "2.1.95",
        "query_text": "Dampak penyesuaian balance Patch 2.1.95 terhadap efektivitas Kaja dan Gord",
        "target_hero": "Kaja;Gord",
        "gold_evidence_documents": "patch_2_1_95;hero_kaja;hero_gord",
        "allowed_document_range": "date <= 2026-08-05 AND patch IN ['2.1.88', '2.1.95']",
        "prohibited_document_keywords": "NONE (Current Patch Evaluation)",
    },
    {
        "query_id": "RAG-Q06-META-EXPLANATION",
        "query_type": "Meta Change Explanation",
        "decision_date": "2026-08-20",
        "decision_patch": "2.1.88",
        "query_text": "Mengapa Guinevere mengalami penurunan drastis dari Tier S ke Tier C pada Patch 2.1.88",
        "target_hero": "Guinevere",
        "gold_evidence_documents": "meta_drift_guinevere;patch_changes;meta_transition",
        "allowed_document_range": "date <= 2026-08-20 AND patch IN ['1.8.44', '2.1.88']",
        "prohibited_document_keywords": "NONE",
    },
]


def build_rag_evaluation_dataset() -> pd.DataFrame:
    logger.info("Constructing RAG evaluation query dataset...")

    df_cases = pd.DataFrame(RAG_BENCHMARK_CASES)
    out_path = PROCESSED_DIR / "rag_evaluation_cases.csv"
    df_cases.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved RAG Evaluation Cases: %s (%d query cases defined)", out_path, len(df_cases))
    return df_cases


def main():
    print()
    print("=" * 70)
    print("TAHAP 11: RAG TEMPORAL EVALUATION PROTOCOL")
    print("=" * 70)
    print()

    df_cases = build_rag_evaluation_dataset()

    print("RAG EVALUATION QUERY CASES:")
    print("-" * 70)
    cols = ["query_id", "query_type", "decision_date", "decision_patch", "gold_evidence_documents"]
    print(df_cases[cols].to_string(index=False))
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
