"""Central Configuration for MLBB AI Coach Prototype (E08)
==========================================================
"""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
CORPUS_DIR = BASE_DIR / "rag_documents"
ARTIFACTS_DIR = BASE_DIR / "app" / "models" / "artifacts"
RESULTS_DIR = BASE_DIR / "results"

# XGBoost Model Configuration
XGBOOST_MODEL_FILE = ARTIFACTS_DIR / "xgboost_draft_model.json"
XGBOOST_METADATA_FILE = ARTIFACTS_DIR / "model_metadata.json"

# RAG Configuration (Config D from E05/E06)
PATCH_ORDER = ["1.7.44", "1.8.20", "1.8.30", "1.8.44", "1.8.84", "1.9.20", "1.9.32", "2.1.88", "2.1.95"]
DEFAULT_PATCH = "1.8.44"
DEFAULT_DATE = "2023-12-15"
DEFAULT_TOP_K = 3

# Multi-factor retrieval weights: 0.40 Lexical + 0.25 Recency + 0.20 Patch + 0.15 Source
WEIGHT_LEXICAL = 0.40
WEIGHT_RECENCY = 0.25
WEIGHT_PATCH = 0.20
WEIGHT_SOURCE = 0.15
RECENCY_TAU_DAYS = 60.0

SOURCE_PRIORITY_WEIGHTS = {
    "esports_match_record": 1.00,
    "official_patch_notes": 0.90,
    "derived_drift_analytics": 0.80,
    "structured_feature_store": 0.70,
}

# LLM Configuration (from E07)
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_NEW_TOKENS = 256
DO_SAMPLE = True
SEED = 42

# Demonstration Test Cases (from verified research queries)
DEMO_TEST_CASES = [
    {
        "category": "Historical (M5 Tournament)",
        "patch": "1.8.44",
        "date": "2023-12-15",
        "query": "Rekomendasi roamer tier-S untuk melawan Nolan jungle pada fase kedua draft M5 patch 1.8.44",
    },
    {
        "category": "Historical (MPL ID S14)",
        "patch": "1.9.20",
        "date": "2024-10-27",
        "query": "Prioritas draft gold lane antara Roger vs Harith pada turnamen MPL ID S14 patch 1.9.20",
    },
    {
        "category": "Historical (M4 Knockout)",
        "patch": "1.7.44",
        "date": "2023-01-14",
        "query": "Prioritas first pick Valentina dan strategi counter ban pada babak knockout M4 patch 1.7.44",
    },
    {
        "category": "Meta Drift (Patch Transition)",
        "patch": "2.1.88",
        "date": "2026-08-20",
        "query": "Mengapa Guinevere mengalami penurunan drastis dari Tier S ke Tier C pada Patch 2.1.88?",
    },
]
