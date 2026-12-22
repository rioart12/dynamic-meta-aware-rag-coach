import sys
from pathlib import Path

# Enforce project root in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

"""Page 1: System Overview and Architecture Dashboard
"""

import streamlit as st
from app.config import (
    MODEL_NAME,
    CORPUS_DIR,
    XGBOOST_MODEL_FILE,
    PATCH_ORDER,
)
from app.data.loader import load_hero_metadata
from app.utils.caching import get_hardware_info

st.set_page_config(page_title="Dashboard | MLBB AI Coach", page_icon="🏠", layout="wide")

st.title("🏠 System Architecture & Overview")
st.caption("E08 Interactive Prototype · Dynamic Meta-Aware AI Coaching System")

# System Status Cards
st.subheader("🖥️ Komponen dan Status Sistem")
c1, c2, c3, c4 = st.columns(4)

df_hero = load_hero_metadata()
hw = get_hardware_info()

with c1:
    st.metric("Hero Catalog", f"{len(df_hero)} Heroes", "100% Indexed")
with c2:
    st.metric("Supported Patches", f"{len(PATCH_ORDER)} Patches", f"{PATCH_ORDER[0]} -> {PATCH_ORDER[-1]}")
with c3:
    st.metric("RAG Corpus", "700 Docs", "Zero Leakage Index")
with c4:
    xgb_label = "Active (SET B)" if XGBOOST_MODEL_FILE.exists() else "Missing"
    st.metric("XGBoost Predictor", xgb_label, "20 Features")

st.divider()

# End-to-End Workflow Diagram
st.subheader("🔄 Alur Kerja End-to-End Sistem")
st.markdown("""
```text
┌────────────────────────┐       ┌────────────────────────┐
│  Interactive 5v5 Draft │ ───>  │ XGBoost Win Predictor  │ ───>  Predicted Winner, Win Rate,
│ (Hero Picks & Ban List)│       │ (SET B Differential)   │       & Key Feature Importance
└────────────────────────┘       └────────────────────────┘
            │
            ▼
┌────────────────────────┐       ┌────────────────────────┐
│  Coaching Query Input  │ ───>  │ Dynamic Meta-Aware RAG │ ───>  Top-K Valid Evidence
│  + Target Patch & Date │       │ (Config D: BM25+Recency│       (Zero Future Leakage)
└────────────────────────┘       └────────────────────────┘
                                              │
                                              ▼
┌────────────────────────┐       ┌────────────────────────┐
│ Explainable AI Coach   │ <───  │ Qwen2.5-1.5B-Instruct  │ ───>  Actionable Recommendation,
│ (Provenance & Cards)   │       │ (Metadata-Aware Prompt)│       Tactics, Evidence Attribution
└────────────────────────┘       └────────────────────────┘
```
""")

st.divider()

# Traceability of Research Experiments
st.subheader("📚 Keterlacakan Riset (Research Traceability E01–E07)")
tab1, tab2, tab3 = st.tabs(["E01–E04 (ML Analytics)", "E05–E06 (Dynamic RAG)", "E07 (Real LLM)"])

with tab1:
    st.markdown("""
    - **E01**: Analisis representasi fitur draf XGBoost (`SET_A`: 12 fitur, `SET_B`: 20 fitur, `SET_C`: 43 fitur). Membuktikan komposisi moderat `SET_B` paling stabil.
    - **E02**: Generalisasi patch. Membuktikan akurasi model statis anjlok pada patch baru (turun hingga 37.14%).
    - **E03**: Pelacakan meta turnover. Membuktikan pergantian top-10 hero mencapai 70%–90% antar patch.
    - **E04**: Adaptasi data recent ($N=25$) secara ketat memulihkan performa model tanpa kebocoran waktu.
    """)

with tab2:
    st.markdown("""
    - **E05**: Dynamic RAG vs Static RAG. Mengeliminasi kebocoran informasi masa depan dari 29.17% ke 0.00%, serta meningkatkan *Same Patch Retrieval* dari 55.56% ke 98.61%.
    - **E06**: Stress-testing adversarial (96 query tantangan). Dynamic RAG Config D terbukti unggul secara signifikan ($p < 0.001$, Wilcoxon).
    """)

with tab3:
    st.markdown("""
    - **E07**: Real LLM Coaching Generation (Qwen2.5-1.5B) & Blind Human Evaluation (288 sampel).
    - Membuktikan Dynamic Meta-Aware RAG (S3) menghasilkan:
      - **Grounding**: 90.89% (vs Static 65.99%)
      - **Usefulness**: 3.36 / 4.0 (vs Static 1.51 / 4.0)
      - **Temporal Consistency**: 100.0% (Zero Leakage)
    """)
