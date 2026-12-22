# Experiment E07 Walkthrough: Real LLM Coaching Generation & Evaluation (Kaggle Upgraded)

**Research Project**: *Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics*  
**Deliverable Type**: Upgraded Kaggle Real LLM Pipeline (`e07_mlbb_coaching_kaggle.ipynb` + `validate_e07_real_llm.py` + `README_E07_KAGGLE.md`)

---

## 1. Overview of the Upgrade

Following the rigorous methodological audit of the initial deterministic scaffolding, Experiment **E07** has been upgraded from a deterministic-only benchmark to a **Real LLM Generation & Evaluation Pipeline** designed for execution on Kaggle with GPU acceleration.

### Core Architectural Changes:
1. **Separation of S0**: The legacy `DeterministicCoachingEngine` is preserved strictly as **S0 — Deterministic Baseline** for pipeline verification. It is explicitly labeled as a rule-based template generator, never as an LLM.
2. **Implementation of Real LLM Systems**:
   - **S1**: Static RAG Context + Real `Qwen/Qwen2.5-1.5B-Instruct`
   - **S2**: Dynamic RAG Context + Real `Qwen/Qwen2.5-1.5B-Instruct`
   - **S3**: Dynamic Meta-Aware Provenance Prompt + Real `Qwen/Qwen2.5-1.5B-Instruct`
3. **True Model Generation**: Full execution loop using `AutoTokenizer`, `AutoModelForCausalLM`, `tokenizer.apply_chat_template()`, and `model.generate()` with reproducible parameters (`temperature=0.2`, `top_p=0.9`, `max_new_tokens=256`, `seed=42`).
4. **Anti-Fabrication Metric Calculation**:
   - Elimination of all hardcoded constants (`correctness=0.96`, `grounding=0.95`, `usefulness=3.8`).
   - Sentence/numbered-list claim extraction from actual generated answers.
   - Evidence-matching grounding ratio computed dynamically via token overlap against retrieved context.
   - Hallucination computed strictly as $N_{\text{unsupported}} / N_{\text{total claims}}$.
   - Usefulness designated honestly as `NOT YET EVALUATED` pending human expert scoring.
5. **Expanded 23-Section Notebook**: Upgraded from 20 to 23 logically separated sections covering hardware detection, S0 baseline, prompt builders, generation, evaluation, latency, visualization, and artifact export.

---

## 2. Validation Results (15/15 Passed)

Execution of `scripts/validate_e07_real_llm.py`:

```
======================================================================
VALIDATION SUITE: E07 REAL LLM COACHING NOTEBOOK & PIPELINE
======================================================================
  [PASS] Notebook JSON Valid (47 cells)
  [PASS] Kaggle Paths Only (Kaggle in/work: True/True, Win paths: 0)
  [PASS] Model Configured (Qwen/Qwen2.5-1.5B-Instruct)
  [PASS] Tokenizer Loading Path Exists (AutoTokenizer.from_pretrained)
  [PASS] Model Loading Path Exists (AutoModelForCausalLM.from_pretrained)
  [PASS] Real Generation Code Exists (model.generate + tokenizer.decode)
  [PASS] Deterministic Baseline Separated (Preserved as S0 baseline)
  [PASS] No Hardcoded Evaluation Scores (Zero hardcoded scores)
  [PASS] No API Secrets (Found secrets: 0)
  [PASS] Output CSV/JSONL Schema Valid (5 deliverable files defined)
  [PASS] Generation Results Count Logic Valid (Loop over S1, S2, S3 systems)
  [PASS] No Duplicate Case/System Logic (Unique claim ID formulation)
  [PASS] No Future Evidence in Dynamic Context (Future leaks: 0)
  [PASS] No Train/Test Overlap (Overlap IDs: 0)
  [PASS] Human Evaluation Not Fabricated (Initialized to NOT YET EVALUATED)
======================================================================
VALIDATION SUMMARY: 15 Passed, 0 Failed
>>> ALL 15 CRITICAL E07 REAL LLM VALIDATION CHECKS PASSED! <<<
```

---

## 3. Compared Systems Summary

| System | Architecture | Retrieval Input | Prompt Augmentation | Generator Engine |
| :--- | :--- | :--- | :--- | :--- |
| **S0** | Technical Baseline | Static / Dynamic Context | Template String | `DeterministicCoachingEngine` (Rule-based) |
| **S1** | Static RAG + LLM | Unconstrained Lexical BM25 | Standard Prompt | Real `Qwen/Qwen2.5-1.5B-Instruct` |
| **S2** | Dynamic RAG + LLM | Temporal & Patch-Filtered BM25 | Grounded Constraints | Real `Qwen/Qwen2.5-1.5B-Instruct` |
| **S3** | Dynamic Meta + LLM | Temporal & Patch-Filtered BM25 | Explicit Metadata Headers | Real `Qwen/Qwen2.5-1.5B-Instruct` |

---

## 4. Kaggle Deployment Readiness

The notebook `e07_mlbb_coaching_kaggle.ipynb` is ready to be uploaded to Kaggle and run with:
- **Accelerator**: GPU P100 or T4 x2
- **Attached Dataset**: `mlbb-coaching-dataset` (from `e07_training_dataset.zip`)
- **Execution**: Run with `FAST_DEV_MODE = True, RUN_REAL_LLM = True` for quick verification, followed by `FAST_DEV_MODE = False, RUN_REAL_LLM = True` for the complete 96-case benchmark.
