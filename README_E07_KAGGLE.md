# Experiment E07: Real LLM Coaching Generation & Evaluation (Kaggle Guide)

**Research Project**: *Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics*

---

## 1. Executive Summary

Experiment **E07** evaluates the downstream generation and coaching advisory quality of open-source Large Language Models (`Qwen/Qwen2.5-1.5B-Instruct`) grounded on the patch-aware dynamic retrieval pipeline developed in E05 and hardened in E06.

The pipeline comprises:
1. **`e07_mlbb_coaching_kaggle.ipynb`**: Upgraded 23-section Jupyter Notebook engineered to execute seamlessly in Kaggle's cloud environment with GPU acceleration.
2. **`e07_training_dataset.zip`**: Standardized coaching benchmark dataset with train/val/test splits (68/16/12) in multi-format representations (JSONL, JSON, CSV).
3. **Four Compared Systems**:
   - **S0 — Deterministic Baseline**: Technical rule-based string template baseline (preserved from initial benchmark).
   - **S1 — Static RAG + Real LLM**: Unconstrained retrieval context fed to real Qwen-2.5-1.5B model.
   - **S2 — Dynamic RAG + Real LLM**: Temporal & patch-filtered context fed to real Qwen-2.5-1.5B model.
   - **S3 — Dynamic Meta-Aware RAG + Real LLM**: Provenance-tagged dynamic context fed to real Qwen-2.5-1.5B model.

---

## 2. Notebook Architecture (23 Sections)

| Section | Title | Description |
| :---: | :--- | :--- |
| **1** | **Environment Setup** | Installs `transformers`, `accelerate`, `sentencepiece`, `bitsandbytes`. |
| **2** | **Configuration** | Central flags: `FAST_DEV_MODE`, `RUN_REAL_LLM`, `RUN_TRAINING`, `TEMPERATURE=0.2`, `TOP_P=0.9`. |
| **3** | **Hardware Detection** | Checks CUDA, GPU Model (e.g. Tesla P100 / T4), VRAM, and PyTorch versions. |
| **4** | **Dataset Discovery** | Resolves dataset from `/kaggle/input/...` or extracts from zip archive. |
| **5** | **Load E06 Artifacts** | Ingests 96 benchmark coaching cases with static and dynamic retrieved contexts. |
| **6** | **Validate Dataset** | Asserts zero duplicate IDs, zero missing fields, zero lookahead temporal leakage. |
| **7** | **Load Deterministic Baseline (S0)** | Runs `DeterministicCoachingEngine` (labeled clearly as technical baseline, not LLM). |
| **8** | **Load Real LLM** | Loads `AutoTokenizer` and `AutoModelForCausalLM` (`Qwen/Qwen2.5-1.5B-Instruct`) in fp16. |
| **9** | **Build S1 Prompt** | Standard system prompt with unconstrained static context. |
| **10** | **Build S2 Prompt** | Grounded prompt with explicit patch & date constraints and dynamic context. |
| **11** | **Build S3 Prompt** | Metadata-aware prompt with per-document `[DOCUMENT ID, Patch, Date, Source]` headers. |
| **12** | **Real LLM Generation** | Executes actual `model.generate()` loop for S1, S2, and S3. |
| **13** | **Save Generation Results** | Exports `e07_real_llm_generation_results.csv` and `.jsonl`. |
| **14** | **Claim Extraction** | Decomposes actual generated answers into atomic claims via linguistic splitting. |
| **15** | **Grounding Evaluation** | Matches claims against retrieved evidence texts via token overlap (SUPPORTED / PARTIAL / UNSUPPORTED). |
| **16** | **Hallucination Evaluation** | Computes hallucination rate strictly as $N_{\text{unsupported}} / N_{\text{total claims}}$. |
| **17** | **Patch & Temporal Evaluation** | Audits patch and date mentions directly from generated texts. |
| **18** | **Human Evaluation Template** | Generates `e07_human_evaluation_template.csv` populated with real model answers (`NOT YET EVALUATED`). |
| **19** | **Statistical Analysis** | Paired Wilcoxon signed-rank test on real observation metrics (alpha=0.05). |
| **20** | **Latency Analysis** | Benchmarks mean, median, and std generation latency per system. |
| **21** | **Visualization** | Generates publication-ready comparative bar charts using Matplotlib (no seaborn). |
| **22** | **Final Report** | Prints structured synthesis report with honest status reporting. |
| **23** | **Export Artifacts** | Exports all deliverable CSVs, reports, and visualization figures to `/kaggle/working/`. |

---

## 3. Kaggle Execution Guide (Step-by-Step)

### Step 1: Upload Dataset to Kaggle
1. Log into your account at [Kaggle](https://www.kaggle.com/).
2. Click **Create** > **New Dataset**.
3. Set Title: `mlbb-coaching-dataset`.
4. Upload `e07_training_dataset.zip` (available in workspace root).
5. Click **Create**.

### Step 2: Import & Configure Notebook
1. Navigate to **Code** > **New Notebook**.
2. Select **File** > **Import Notebook**, and upload `e07_mlbb_coaching_kaggle.ipynb`.
3. In the right-hand panel:
   - **Accelerator**: Select **GPU P100** or **GPU T4 x2**.
   - **Internet**: Toggle **On** (required for downloading HuggingFace model weights).
   - **Input**: Click **+ Add Input**, search for `mlbb-coaching-dataset`, and click **Add**.

### Step 3: Set Execution Flags (Cell 2)
- **For Quick Smoke Test (5 cases)**:
  ```python
  FAST_DEV_MODE = True
  RUN_REAL_LLM = True
  ```
- **For Full Experiment (All 96 cases)**:
  ```python
  FAST_DEV_MODE = False
  RUN_REAL_LLM = True
  ```
- **For Baseline Only (No GPU needed)**:
  ```python
  FAST_DEV_MODE = True
  RUN_REAL_LLM = False
  ```

### Step 4: Run All Cells
Click **Run All** (or run sequentially from Cell 1 to 47).

### Step 5: Download Deliverables
From `/kaggle/working/`, download:
- `e07_real_llm_generation_results.csv` (All model outputs with prompts and generation times)
- `e07_real_llm_generation_results.jsonl` (Full JSONL records)
- `e07_claim_evaluation.csv` (Extracted claims and grounding status)
- `e07_real_llm_results.csv` (Aggregated metrics per system)
- `e07_statistical_comparison.csv` (Wilcoxon test statistics)
- `e07_human_evaluation_template.csv` (Human evaluation sheet containing model answers)
- `e07_real_llm_evaluation.png` (Matplotlib comparative figure)
- `e07_real_llm_report.md` (Final Markdown report)

---

## 4. Scientific Rigor & Anti-Fabrication Guarantees

1. **Zero Hardcoded Metrics**: All grounding, hallucination, patch consistency, and temporal consistency metrics are dynamically computed from the actual text produced by `model.generate()`.
2. **Human Evaluation Isolation**: Usefulness is designated as `NOT YET EVALUATED` until an independent expert coaching panel reviews the generated answers.
3. **Deterministic Separation**: The S0 deterministic baseline is maintained as a technical baseline and is never represented as an LLM output.
4. **SFT Data Warning**: Training targets in the dataset reflect deterministic attribution scaffolding and must not be cited as gold human expert coaching without prior human curation.
