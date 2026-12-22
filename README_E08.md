# Experiment E08: Interactive AI Coach Prototype Guide

**Research Project**: *Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics*  
**Stage**: *E08 Prototype Demonstration (Non-Statistical)*  
**Framework**: Streamlit + Scikit-Learn / XGBoost + Okapi BM25 + HuggingFace Transformers

---

## 1. Project Overview & Objectives

Experiment **E08** translates the verified empirical discoveries of Experiments E01 through E07 into a unified, interactive **Web Application Prototype**. 

E08 is designed as a **downstream prototype demonstration** for esports coaches, analysts, and tournament teams, rather than a new statistical experiment.

### Core Research Capabilities Integrated:
1. **Interactive Draft Board (E01–E04)**: Real-time 5v5 Blue vs. Red drafting with automatic tournament rule validation (zero duplicates, banned hero pick prevention), win probability prediction powered by the locked XGBoost model (`SET_B` 20 features), and feature contribution analysis.
2. **Dynamic Meta-Aware Knowledge Retrieval (E05–E06)**: Okapi BM25 retrieval over 700 verified JSON tournament match records, patch notes, and meta drift documents, strictly governed by **Strict Temporal Filtering** (`doc.date <= decision_date`) and **Patch Pruning** (`doc.patch <= target_patch`).
3. **Conversational AI Coaching (E07)**: Provenance-aware LLM coaching reasoning powered by `Qwen/Qwen2.5-1.5B-Instruct` using the winning **S3 Metadata-Aware Prompt** with structured document headers and calibrated uncertainty.
4. **Audit Provenance & Research Traceability**: Complete audit trail logger capturing query, target patch, decision timestamp, retrieved evidence document IDs, and generation latency.
5. **Research Dashboard**: Interactive visualization of verified benchmark results across E01–E07 with formal Wilcoxon signed-rank significance tables.

---

## 2. End-to-End System Architecture

```text
User Input (Interactive UI)
├── Draft Board: 5 Blue Picks + 5 Red Picks + Ban List
└── Coaching Query: Target Patch + Decision Cutoff Date + Query Text
       │
       ├──> [Module 1: Draft Win Predictor]
       │    ├── Feature Extractor: 20 Differential Features (SET B)
       │    ├── XGBoost Classifier (Historical Pro Matches N=286)
       │    └── Outputs: Blue/Red Win Probabilities + Key Feature Weights
       │
       └──> [Module 2: Dynamic Meta-Aware RAG Engine]
            ├── Document Corpus: 700 JSON Documents (rag_documents/)
            ├── Filter 1: Strict Temporal Filter (doc.date <= decision_date)
            ├── Filter 2: Patch Pruning (doc.patch <= target_patch)
            ├── Multi-Factor Ranker: 0.40 Lexical + 0.25 Recency + 0.20 Patch + 0.15 Source
            └── Outputs: Top-K Grounded Evidence Context Pack
                     │
                     ▼
            [Module 3: Qwen2.5-1.5B Coaching Reasoner]
            ├── Provenance Metadata Prompt (S3 Structure)
            ├── Model Generation (temp=0.2, top_p=0.9, max_tokens=256)
            └── Outputs: Structured Coaching Breakdown + Expandable Evidence Cards
```

---

## 3. Installation & Setup

### Prerequisites:
- Python 3.10 or higher
- NVIDIA GPU with CUDA support (recommended for live LLM generation; CPU mode supported automatically)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Verify Artifacts
Ensure all research artifacts are in place by running the validation suite:
```bash
python scripts/validate_e08.py
```

---

## 4. Running the Application

Launch the Streamlit interactive dashboard:
```bash
streamlit run app/app.py
```

The application will open in your default browser at `http://localhost:8501`.

---

## 5. Navigation & Demonstration Walkthrough

### Page 1: 🏠 Dashboard (`pages/1_🏠_Dashboard.py`)
- Live component status: Hero catalog (126 heroes), RAG corpus (700 docs), XGBoost model (`SET_B`), and CUDA/CPU hardware state.
- Research traceability tabs summarizing findings from E01 through E07.

### Page 2: ⚔️ Draft Analyzer (`pages/2_⚔️_Draft_Analyzer.py`)
- Select 5 Blue heroes, 5 Red heroes, and tournament bans.
- Use preset buttons to instantly load real tournament drafts:
  - *M5 Grand Final Game 5* (Devu vs. Geek Fam ID)
  - *MPL ID S14 Grand Final* (Team Liquid ID vs. RRQ Hoshi)
- Click **Prediksi Kemenangan Draf (XGBoost)** to inspect:
  - Blue Win Probability vs. Red Win Probability
  - Predicted Winner & Confidence
  - Feature Importance Breakdown (Counter hits, Pro win rate diff, Base HP/Atk diff).

### Page 3: 🧠 AI Coach (`pages/3_🧠_AI_Coach.py`)
- Set **Target Patch** (e.g. `1.8.44`) and **Decision Cutoff Date** (e.g. `2023-12-15`).
- Select from pre-registered research test cases or enter custom queries.
- Inspect the 2-column response:
  - **Left Column**: Structured AI Coach Advice (Recommendation, Why, How to Execute, Document Citations, Patch Context, Calibrated Confidence).
  - **Right Column**: Expandable Evidence Cards with verification badges (`✅ Same Patch`, `✅ Valid Date`).
- View the **Audit Provenance Log** at the bottom of the page.

### Page 4: 📊 Research Results (`pages/4_📊_Research.py`)
- Explore verified quantitative tables:
  - E07 Real LLM Human Evaluation (S1 vs. S2 vs. S3)
  - Paired Wilcoxon Signed-Rank Tests ($p < 0.001$)
  - E05/E06 Retrieval Benchmarks (Precision@3, MRR, Zero Leakage)
  - E01–E04 Draft Win Prediction and Meta Turnover tracking.

### Page 5: ℹ️ About (`pages/5_ℹ️_About.py`)
- Research methodology, dataset provenance, system boundaries, and BibTeX citation.

---

## 6. Known Limitations & Research Traceability

1. **Downstream Prototype Designation**: E08 demonstrates system utility. All scientific claims must cite benchmark metrics established in E01–E07.
2. **CPU Generation Latency**: On machines without discrete CUDA GPUs, neural text generation via `Qwen2.5-1.5B` requires additional processing time. The system provides a live context pack synthesis mode when model weights are not loaded.
3. **Zero Fabrication**: If any required model artifact is deleted or unindexed, the system displays an explicit warning (`"XGBoost artifact belum tersedia"`), guaranteeing zero fabricated predictions.
