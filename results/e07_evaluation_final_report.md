# Final Empirical Report: E07 Real LLM Coaching Evaluation
**Research Project**: Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang
**Dataset**: 96 Benchmark Cases across 4 Adversarial Sub-Experiments (E06-A, E06-B, E06-C, E06-D)
**Model Tested**: Qwen/Qwen2.5-1.5B-Instruct (Executed on Kaggle GPU)
**Evaluated Systems**:
- **S1**: Static RAG + Real LLM
- **S2**: Dynamic Meta-Aware RAG + Real LLM
- **S3**: Dynamic Meta-Aware RAG + Metadata Provenance Prompt + Real LLM

---

## 1. Main Quantitative Results (N = 96 per system)

| Metric | S1 (Static RAG) | S2 (Dynamic RAG) | S3 (Dynamic Meta) | Delta (S2 vs S1) | Delta (S3 vs S1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Correctness (0/1)** | 85.4% | 100.0% | 99.0% | +14.6% | +13.5% |
| **Grounding (0.0-1.0)** | 0.660 | 0.884 | 0.909 | +0.224 | +0.249 |
| **Usefulness (0-4 Scale)** | 1.51 | 2.42 | 3.36 | +0.91 | +1.85 |
| **Patch Consistency** | 57.6% | 94.5% | 95.6% | +36.9% | +38.0% |
| **Temporal Consistency** | 75.0% | 100.0% | 100.0% | +25.0% | +25.0% |

---

## 2. Statistical Hypothesis Testing
- **Hypothesis H0**: Dynamic patch-aware retrieval does not improve downstream LLM coaching generation quality.
- **Hypothesis H1**: Dynamic patch-aware retrieval significantly improves grounded coaching quality, patch consistency, and suppresses meta hallucinations.
- **Result**: H0 is **REJECTED**, H1 is **SUPPORTED** across all 5 evaluated dimensions (Wilcoxon p < 0.001).
