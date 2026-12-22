"""Tahap 14: Experiment Matrix Specification
============================================
Katalog formal seluruh eksperimen riset E01 s/d E06 dengan status 'PROTOCOL_ONLY'.
Tidak ada model yang dijalankan pada tahap ini.

Output: reports/experiment_matrix.csv
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

BASE_DIR = Path(".")
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("ExperimentMatrix")

EXPERIMENTS = [
    {
        "experiment_id": "E01",
        "objective": "Draft Win Prediction (Supervised ML benchmark across expanding temporal windows)",
        "input_data": "matches_extended.csv + candidate_features.csv",
        "target": "is_blue_win",
        "decision_stage": "PRE_MATCH",
        "temporal_protocol": "Protocol A (Forward Expanding Window FOLD-A1 to A4)",
        "features": "SET A (Minimal 12) vs SET B (Moderate 20)",
        "baseline": "Expanding Window Majority Class & Draft Heuristic",
        "metrics": "Accuracy, ROC-AUC, Brier Score, Log Loss",
        "training_required": True,
        "status": "PROTOCOL_ONLY",
    },
    {
        "experiment_id": "E02",
        "objective": "Patch Generalization (Zero-shot / few-shot transfer to unseen balance patch)",
        "input_data": "matches_extended.csv (Unseen Patch Holdouts M5, S13, S14, M6)",
        "target": "is_blue_win",
        "decision_stage": "PRE_MATCH",
        "temporal_protocol": "Patch Holdout Plan (Strict test_patch > train_patches)",
        "features": "SET A + Patch Note Indicators",
        "baseline": "Static Pre-Patch Draft Heuristic",
        "metrics": "Transfer Accuracy Drop, ROC-AUC Retention, Calibration Error",
        "training_required": True,
        "status": "PROTOCOL_ONLY",
    },
    {
        "experiment_id": "E03",
        "objective": "Meta Adaptation Tracking (Quantifying speed of hero priority convergence)",
        "input_data": "drafts_extended.csv + meta_transition.csv",
        "target": "Hero Pick/Ban Frequency Shift",
        "decision_stage": "PRE_DRAFT",
        "temporal_protocol": "Longitudinal Patch Chronology (1.7.44 to 1.9.32)",
        "features": "Contest Rate Deltas, Patch Adjustment Types",
        "baseline": "Historical Moving Average",
        "metrics": "Spearman Rho, Kendall Tau, Top-10 Hero Rank Stability",
        "training_required": False,
        "status": "PROTOCOL_ONLY",
    },
    {
        "experiment_id": "E04",
        "objective": "Data Efficiency Curve (Minimum N recent matches needed to reconstruct meta)",
        "input_data": "matches_extended.csv (Recent Sliding Windows N in [25, 50, 100, 150, 200])",
        "target": "Top-15 Contested Hero Overlap & Model Accuracy",
        "decision_stage": "PRE_MATCH",
        "temporal_protocol": "Rolling Recent Horizon per Patch",
        "features": "SET A",
        "baseline": "Uninformed Guess Baseline",
        "metrics": "Overlap@15, Accuracy vs N, Sample Efficiency Gradient",
        "training_required": True,
        "status": "PROTOCOL_ONLY",
    },
    {
        "experiment_id": "E05",
        "objective": "Patch-Aware Temporal RAG Retrieval Evaluation",
        "input_data": "rag_documents/ (471 JSON docs) + rag_evaluation_cases.csv",
        "target": "Gold Evidence Retrieval Relevance",
        "decision_stage": "DURING_DRAFT",
        "temporal_protocol": "Strict doc_date <= query_date (Zero Look-Ahead Filter)",
        "features": "Temporal Filtered BM25 / Semantic Query",
        "baseline": "Unfiltered Full-Corpus Retrieval",
        "metrics": "Precision@3, Recall@5, MRR, Temporal Leakage Rate (Target 0.0%)",
        "training_required": False,
        "status": "PROTOCOL_ONLY",
    },
    {
        "experiment_id": "E06",
        "objective": "Human Expert Coaching Assessment (Double-blind tactical evaluation)",
        "input_data": "coaching_cases.json + Retrieved Excerpts",
        "target": "Likert Scores on 5 Quality Dimensions",
        "decision_stage": "DURING_DRAFT",
        "temporal_protocol": "Case-Specific Timestamp Matching",
        "features": "Generated Tactical Recommendation Excerpts",
        "baseline": "Rule-Based Heuristic Coach",
        "metrics": "Correctness, Evidence Grounding, Actionability, Explanation, Patch Relevance",
        "training_required": False,
        "status": "PROTOCOL_ONLY",
    },
]


def main():
    out_csv = REPORTS_DIR / "experiment_matrix.csv"
    keys = [
        "experiment_id", "objective", "input_data", "target", "decision_stage",
        "temporal_protocol", "features", "baseline", "metrics", "training_required", "status"
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(EXPERIMENTS)

    logger.info("Saved Experiment Matrix: %s (%d experiments cataloged)", out_csv, len(EXPERIMENTS))
    print(f"Experiment Matrix Cataloged: {len(EXPERIMENTS)} experiments -> {out_csv.resolve()}")


if __name__ == "__main__":
    main()
