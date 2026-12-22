# Experiment E08 Walkthrough: Interactive AI Coach Prototype

**Research Project**: *Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics*  
**Stage**: *E08 Prototype Demonstration (Non-Statistical)*  
**Final Status**: **READY FOR DEMO**

---

## 1. Project Architecture & Structure

The codebase has been engineered into a clean, modular Streamlit architecture:

```text
app/
├── app.py                      # Main entrypoint & multipage UI
├── config.py                   # Central configuration (Model, RAG weights, paths, demo queries)
├── pages/
│   ├── 1_🏠_Dashboard.py        # System architecture, component status, research summary
│   ├── 2_⚔️_Draft_Analyzer.py   # Interactive draft board (5v5), XGBoost win prediction, features
│   ├── 3_🧠_AI_Coach.py        # Conversational coaching, Dynamic Meta-Aware RAG, evidence cards
│   ├── 4_📊_Research.py        # Empirical benchmark visualizer (E01–E07, Wilcoxon tests)
│   └── 5_ℹ️_About.py           # Methodology, limitations, system provenance, BibTeX citation
├── models/
│   ├── xgboost_model.py        # XGBoost draft win predictor & 20-feature differential extractor
│   ├── llm_model.py            # Qwen2.5-1.5B loader, prompt formatter & generator
│   └── artifacts/              # Serialized XGBoost model (xgboost_draft_model.json + metadata)
├── rag/
│   ├── retriever.py            # Dynamic Meta-Aware RAG Engine (Config D BM25)
│   ├── filters.py              # Strict Temporal Filter & Patch Filter
│   ├── ranking.py              # Recency & source weighting functions
│   └── provenance.py           # Audit trail logger (query, docs, prompt, latency, timestamp)
├── data/
│   ├── loader.py               # Cached data loaders (heroes, patches, matches, corpus)
│   └── metadata.py             # Patch metadata, hero roles, lanes, tier weights
└── utils/
    ├── validation.py           # Draft rules validation (no dupes, ban checks, role counts)
    └── caching.py              # Streamlit cache helpers & hardware detection

tests/
├── test_rag.py                 # RAG filter and multi-factor ranking tests
├── test_prediction.py          # Draft feature extraction & validation tests
└── test_data.py                # Dataset loaders & corpus index tests

scripts/
├── train_e08_xgboost.py        # Serializes pre-registered E01 XGBoost model
└── validate_e08.py             # 13-point automated validation suite
```

---

## 2. Research Artifacts Discovered & Reused

| Research Stage | Discovered Artifact in Repository | Role in E08 Application | Status |
| :--- | :--- | :--- | :---: |
| **E01–E04** | `candidate_features.csv` & `feature_sets.json` | Trained locked `SET_B` (20 features) XGBoost draft predictor | ✅ Reused |
| **E01–E04** | `hero_meta.csv` & `patch_changes.csv` | Real-time feature calculation and hero stats lookup | ✅ Reused |
| **E05–E06** | `rag_documents/` (700 JSON docs) & `rag_corpus_index.json` | Knowledge base for tournament match evidence and patch notes | ✅ Reused |
| **E05–E06** | `scripts/rag_retrieval_engine.py` & `43_dynamic_rag.py` | Config D retrieval algorithm (BM25 + Temporal + Patch + Recency) | ✅ Reused |
| **E07** | `e07_training_dataset/prompts/metadata_aware_prompt.txt` | S3 Metadata-Aware Prompt formulation for Qwen LLM | ✅ Reused |
| **E07** | `results/e07_evaluation_system_summary.csv` & `e07_wilcoxon_tests.csv` | Research dashboard data tables (labeled "Research Benchmark") | ✅ Reused |

---

## 3. Verification & Validation Results

### A. Unit Tests (`python -m unittest discover tests`)
- **16 Tests Executed**: 16 Passed, 0 Failed, 0 Errors.
- Verified: Temporal filter, patch filter, recency decay, source weighting, draft validation (duplicates, bans), feature engineering, corpus loading.

### B. Automated Validation Suite (`python scripts/validate_e08.py`)
```text
======================================================================
VALIDATION SUITE: E08 INTERACTIVE AI COACH PROTOTYPE
======================================================================
  [PASS] Streamlit Entry Point Exists (app.py + 5 pages)
  [PASS] App Imports Valid (All core modules import cleanly)
  [PASS] XGBoost Artifact Discovered (Model JSON + Metadata)
  [PASS] RAG Corpus Discovered (700 JSON documents)
  [PASS] Qwen Configuration Valid (Model: Qwen/Qwen2.5-1.5B-Instruct)
  [PASS] No Hardcoded Credentials (Zero secrets found)
  [PASS] No Fake Prediction Values (Strict model.predict_proba inference)
  [PASS] No Fake Retrieval Documents (Retrieves from DocumentCorpus)
  [PASS] Temporal Filter Implemented (Strict date <= decision_date)
  [PASS] Patch Filter Implemented (Strict patch <= target_patch)
  [PASS] Evidence Provenance Implemented (Audit logging trace active)
  [PASS] Requirements Valid (requirements.txt configured)
  [PASS] Unit Tests Pass (16 tests ran successfully)
======================================================================
VALIDATION SUMMARY: 13 Passed, 0 Failed
>>> ALL 13 E08 PROTOTYPE VALIDATION CHECKS PASSED! <<<
```

### C. Streamlit Headless Server Smoke Test
- Successfully launched on `http://localhost:8501` with zero runtime errors.

---

## 4. How to Run the Application

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run automated validation
python scripts/validate_e08.py

# 3. Launch Streamlit prototype
streamlit run app/app.py
```
