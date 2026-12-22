# Dynamic Meta-Aware RAG & Explainable AI Coach

Research and interactive prototype for **Dynamic Meta-Aware AI Coaching** in Mobile Legends: Bang Bang (MLBB), combining XGBoost draft win prediction, temporal/patch-filtered Okapi BM25 retrieval, and provenance-grounded LLM reasoning (`Qwen/Qwen2.5-1.5B-Instruct`).

## Overview

Static RAG pipelines often mix outdated patch mechanics with current match queries. This repository addresses that issue across a multi-stage experimental pipeline (E01 to E08):

- **Draft Win Prediction (`XGBoost`, `SET_B` 20 features):** Estimates Blue vs. Red win probabilities from historical pro match drafts (`N = 286`) with feature contribution breakdowns.
- **Temporal & Patch-Aware Retrieval (`Okapi BM25`):** Queries a 700-document JSON corpus (`rag_documents/`) constrained by strict temporal filtering (`doc.date <= decision_date`) and patch pruning (`doc.patch <= target_patch`).
- **Provenance-Grounded Generation (`S3` Prompting):** Supplies `[DOCUMENT ID, Patch, Date, Source]` headers to `Qwen/Qwen2.5-1.5B-Instruct` and evaluates claim support and hallucination rate against retrieved evidence.
- **Interactive Prototype (`app/`):** Streamlit application integrating the Draft Analyzer, AI Coach, and experiment benchmark visualizations.

## Repository Structure

```text
.
├── app/                              # Streamlit interactive prototype (E08)
├── scripts/                          # Dataset processing, evaluation, and validation scripts
├── tests/                            # Automated verification tests
├── rag_documents/                    # Structured JSON knowledge corpus (700 documents)
├── figures/                          # Comparative benchmark charts
├── reports/                          # Experiment logs and evaluation reports
├── results/                          # JSON/CSV outputs from experiments
├── process_mlbb_dataset.py           # Dataset preprocessing pipeline
├── example_xgboost_rag_pipeline.py   # Reference XGBoost + RAG pipeline example
├── e07_mlbb_coaching_kaggle.ipynb    # Kaggle GPU evaluation notebook (E07)
├── README_E07_KAGGLE.md              # Detailed guide for E07 Kaggle execution
└── README_E08.md                     # Detailed guide for E08 Streamlit prototype
```

## Quick Start

```bash
pip install -r requirements.txt
python scripts/validate_e08.py
streamlit run app/app.py
```

For full experiment methodology and Kaggle reproduction steps, see [README_E07_KAGGLE.md](./README_E07_KAGGLE.md) and [README_E08.md](./README_E08.md).
