"""Tahap 17: Final Pre-Training Gate Verification
=================================================
Memeriksa kelengkapan seluruh artefak tata kelola pra-pelatihan:
1. dataset manifest exists
2. temporal split exists
3. feature matrix exists
4. leakage matrix exists
5. feature sets exist
6. baseline protocol exists
7. RAG protocol exists
8. metrics contract exists
9. experiment matrix exists

Menghitung status gerbang kesiapan (PRETRAINING_GATE):
Jika seluruh 6 pilar terpenuhi -> PRETRAINING_GATE = PASSED
Jika salah satu gagal -> PRETRAINING_GATE = BLOCKED

PENTING: JIKA PASSED, STOP. TIDAK MELATIH MODEL.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Any

# ============================================================
# PATHS & SETUP
# ============================================================
BASE_DIR = Path(".")
REPORTS_DIR = BASE_DIR / "reports"
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("PretrainingGate")


def evaluate_pretraining_gate() -> Dict[str, Any]:
    logger.info("Executing Final Pre-Training Gate Audit...")

    # Required artifacts check
    checks = {
        "dataset_manifest": (REPORTS_DIR / "dataset_manifest.json").exists(),
        "temporal_split": (PROCESSED_DIR / "temporal_split_manifest.csv").exists(),
        "feature_matrix": (REPORTS_DIR / "decision_time_feature_matrix.csv").exists(),
        "leakage_matrix": (REPORTS_DIR / "final_leakage_matrix.csv").exists(),
        "feature_sets": (REPORTS_DIR / "feature_sets.json").exists(),
        "baseline_protocol": (REPORTS_DIR / "baseline_protocol.md").exists(),
        "rag_protocol": (PROCESSED_DIR / "rag_evaluation_cases.csv").exists(),
        "metrics_contract": (REPORTS_DIR / "metrics_contract.md").exists(),
        "experiment_matrix": (REPORTS_DIR / "experiment_matrix.csv").exists(),
        "target_definition": (REPORTS_DIR / "target_definition.md").exists(),
        "reproducibility_contract": (REPORTS_DIR / "reproducibility_contract.md").exists(),
        "human_eval_protocol": (REPORTS_DIR / "human_evaluation_protocol.md").exists(),
        "data_efficiency_protocol": (REPORTS_DIR / "data_efficiency_protocol.md").exists(),
    }

    # Pillar Evaluation
    pillars = {
        "DATA_LOCKED": checks["dataset_manifest"] and (PROCESSED_DIR / "matches_extended.csv").exists(),
        "TEMPORAL_PROTOCOL_LOCKED": checks["temporal_split"] and (REPORTS_DIR / "patch_holdout_plan.csv").exists(),
        "LEAKAGE_PROTOCOL_LOCKED": checks["leakage_matrix"] and checks["target_definition"],
        "FEATURE_PROTOCOL_LOCKED": checks["feature_matrix"] and checks["feature_sets"],
        "RAG_PROTOCOL_LOCKED": checks["rag_protocol"] and (BASE_DIR / "mlbb_dynamic_dataset" / "rag_documents").exists(),
        "EVALUATION_PROTOCOL_LOCKED": checks["baseline_protocol"] and checks["metrics_contract"] and checks["experiment_matrix"],
    }

    all_passed = all(pillars.values())
    gate_status = "PASSED" if all_passed else "BLOCKED"

    result = {
        "dataset_version": "EXP-BASE-v1.0",
        "pretraining_gate_status": gate_status,
        "all_checks_passed": all_passed,
        "pillars": pillars,
        "individual_file_checks": checks,
    }

    return result


def main():
    print()
    print("=" * 70)
    print("TAHAP 17: FINAL PRE-TRAINING GATE AUDIT")
    print("=" * 70)
    print()

    res = evaluate_pretraining_gate()

    print("GOVERNANCE PILLAR STATUS:")
    print("-" * 70)
    for p, status in res["pillars"].items():
        status_str = "LOCKED / PASSED" if status else "FAILED / BLOCKED"
        print(f"  {p:<30}: {status_str}")

    print("-" * 70)
    print(f"PRETRAINING_GATE STATUS: >>> {res['pretraining_gate_status']} <<<")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
