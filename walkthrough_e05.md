# Walkthrough: Experiment E05 — Dynamic Meta-Aware RAG

**Study**: Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics  
**Date**: 2026-09-07  
**Status**: COMPLETED & RIGOROUSLY VALIDATED

---

## 1. Executive Summary

Experiment E05 evaluated whether **Dynamic Meta-Aware Retrieval** improves evidence relevance and grounding compared with **Static Lexical Retrieval** for Mobile Legends: Bang Bang coaching queries without model training, neural embeddings, or LLM API calls.

The benchmark established 24 deterministic queries across 6 coaching categories (Q1–Q6) evaluated against 72 gold evidence records from a 700-document structured corpus (133 hero knowledge, 148 patch changes, 133 meta drift, 286 pro match executions).

### Core Results:
- **Future Information Leakage**: **0.00% in Dynamic RAG** vs **29.17% in Static RAG** ($K=3$).
- **Retrieval Precision@3**: Increased from **0.1667 to 0.2083 (+24.9%)**.
- **Retrieval Recall@5**: Increased from **0.2222 to 0.3889 (+75.0%)**.
- **nDCG@5**: Increased from **0.2278 to 0.3267 (+43.4%)**.
- **Patch Congruence (Top-3)**: **98.61% same-patch** in Dynamic RAG vs **55.56%** in Static RAG.
- **Evidence Age**: Median evidence age is **0.0 days (mean +2.3 days)** in Dynamic RAG vs **-119.1 days** in Static RAG (which was distorted by future documents).

---

## 2. Benchmark Comparison Table

```text
============================================
E05 DYNAMIC META-AWARE RAG
============================================

Queries: 24 (6 categories x 4 queries: 17 historical, 7 current)
Gold Evidence Documents: 72 gold pairs (47 primary relevance=2, 25 supporting relevance=1)

STATIC RAG (Baseline B):
Precision@3: 0.1667
Recall@3:    0.1667
MRR:         0.3403

DYNAMIC RAG (Proposed):
Precision@3: 0.2083 (+24.9%)
Recall@3:    0.2083 (+24.9%)
MRR:         0.3472 (+2.0%)

Future Leakage:
Static:      29.17% (21/72 docs at K=3; 33.33% at K=1)
Dynamic:     0.00% (0/72 docs at K=3; 0/240 across all K)

Mean Evidence Age:
Static:      -119.1 days (Future-skewed)
Dynamic:     +2.3 days (Temporally valid)

Same Patch Retrieval:
Static:      55.56%
Dynamic:     98.61%

Ablation Best Configuration:
Config D (Lexical BM25 + Temporal Filter + Patch Filter + Recency/Source Weighting)

HYPOTHESIS:
SUPPORTED

READY FOR E06:
YES
============================================
```

---

## 3. Detailed Deliverables & Artifact Inventory

1. **Pre-Registered Formula**:
   - [dynamic_retrieval_formula.md](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/dynamic_retrieval_formula.md): Formula locked *a priori* with $w_1=0.40, w_2=0.25, w_3=0.20, w_4=0.15$.
2. **Benchmark & Gold Data**:
   - `mlbb_dynamic_dataset/processed/rag_benchmark_queries.csv` (24 queries across Q1–Q6)
   - `mlbb_dynamic_dataset/processed/rag_gold_set.csv` (72 gold evidence pairs)
3. **Retrieval Results & Audits**:
   - `results/e05_static_retrieval.csv` (240 ranked static retrievals)
   - `results/e05_dynamic_retrieval.csv` (240 ranked dynamic retrievals)
   - `results/e05_retrieval_metrics.csv` (Precision, Recall, MRR, nDCG across $K \in \{1, 3, 5, 10\}$)
   - `results/e05_ablation.csv` (Ablation configurations A $\to$ B $\to$ C $\to$ D)
   - `results/e05_temporal_audit.csv` (0% leakage verification across all $K$)
   - `results/e05_patch_relevance.csv` (Patch congruence and evidence age distribution)
   - `results/e05_claim_evidence_matrix.csv` & `results/e05_grounding_labels.csv` (25 coaching claims grounding analysis)
   - `results/e05_static_dynamic_comparison.csv` (Per-query comparison)
4. **Context Packs & Human Eval Preparation**:
   - `results/rag_context_packs/context_pack_*.json` (24 individual query context packs)
   - `mlbb_dynamic_dataset/processed/e06_human_evaluation_cases.json` (Side-by-side context cases ready for E06 human evaluation)
5. **Publication-Quality Figures**:
   - `figures/e05_precision_at_k.png`
   - `figures/e05_recall_at_k.png`
   - `figures/e05_mrr.png`
   - `figures/e05_evidence_age.png`
   - `figures/e05_patch_relevance.png`
6. **Formal Research Report**:
   - `results/e05_report.md`
7. **Validation Script**:
   - `scripts/47_validate_e05.py` (10/10 automated audit checks passed)
