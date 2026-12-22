"""MLBB AI Coach Prototype — Main Entrypoint (E08)
=================================================
"Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data,
Patch-Aware RAG, and Explainable Gameplay Analytics."
"""

import sys
from pathlib import Path

# Enforce project root in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from app.config import (
    PATCH_ORDER,
    DEFAULT_PATCH,
    DEFAULT_DATE,
    XGBOOST_MODEL_FILE,
    CORPUS_DIR,
)
from app.data.loader import load_hero_metadata
from app.utils.caching import get_hardware_info

# Page Configuration
st.set_page_config(
    page_title="MLBB AI Coach | Dynamic Meta-Aware System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 800; color: #1e3a8a; margin-bottom: 0.2rem; }
    .sub-title { font-size: 1.1rem; color: #475569; margin-bottom: 1.5rem; }
    .status-badge { padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; }
    .badge-ok { background-color: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }
    .badge-warn { background-color: #fef9c3; color: #854d0e; border: 1px solid #fef08a; }
</style>
""", unsafe_allow_html=True)


def main():
    st.markdown('<div class="main-title">🛡️ Dynamic Meta-Aware AI Coach for MLBB</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Interactive Research Prototype (Experiment E08) · Integrating E01–E07</div>', unsafe_allow_html=True)

    # Sidebar Information
    with st.sidebar:
        st.header("⚙️ System Status")
        hw = get_hardware_info()
        st.caption(f"**Hardware**: {hw['status']}")

        xgb_status = "Available" if XGBOOST_MODEL_FILE.exists() else "Missing"
        xgb_class = "badge-ok" if xgb_status == "Available" else "badge-warn"
        st.markdown(f"**XGBoost Draft Model**: <span class='status-badge {xgb_class}'>{xgb_status}</span>", unsafe_allow_html=True)

        corpus_status = "700 Docs Indexed" if CORPUS_DIR.exists() else "Missing"
        corpus_class = "badge-ok" if CORPUS_DIR.exists() else "badge-warn"
        st.markdown(f"**RAG Corpus**: <span class='status-badge {corpus_class}'>{corpus_status}</span>", unsafe_allow_html=True)

        st.divider()
        st.caption("🔬 **Research Project**: Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang")
        st.caption("📌 **Stage**: E08 Prototype Demonstration (Non-Statistical)")

    # Main Dashboard View
    st.markdown("""
    ### 🎯 Selamat Datang di Prototipe AI Coach MLBB
    Aplikasi ini merupakan **hilirisasi prototipe** dari seluruh rangkaian eksperimen penelitian:
    - **E01–E04**: Prediksi probabilitas kemenangan draf (*win rate predictor*) berbasis machine learning **XGBoost**.
    - **E05–E06**: *Dynamic Meta-Aware Retrieval-Augmented Generation* (RAG) dengan penapisan waktu dan kesesuaian patch aktif.
    - **E07**: Penalaran instruksi coaching berbasis open-weight LLM (*Qwen2.5-1.5B-Instruct*) yang terikat ketat pada bukti faktual.
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("### ⚔️ Draft Analyzer\nPapan draf interaktif 5v5 Blue vs Red dengan validasi turnamen dan prediksi probabilitas kemenangan XGBoost.")
    with col2:
        st.success("### 🧠 Conversational AI Coach\nTanyakan strategi counter pick, analisis patch, atau duel lane dengan bukti faktual RAG yang bebas kebocoran waktu.")
    with col3:
        st.warning("### 📊 Research Dashboard\nEksplorasi tabel benchmark empiris dan bukti uji statistik Wilcoxon dari eksperimen E01 sampai E07.")

    st.divider()
    st.markdown("""
    #### 🧭 Panduan Navigasi Cepat
    Silakan gunakan menu navigasi di **Sidebar kiri**:
    1. **`2_⚔️_Draft_Analyzer`**: Uji coba kombinasi draf 5v5 dan lihat fitur pendukung kemenangan tim.
    2. **`3_🧠_AI_Coach`**: Ajukan pertanyaan taktis turnamen dengan penyesuaian tanggal dan patch aktif.
    3. **`4_📊_Research`**: Lihat bukti empiris mengapa Dynamic RAG mengalahkan Static RAG ($p < 0.001$).
    4. **`5_ℹ️_About`**: Baca metodologi, batasan teknis, dan etika penelitian.
    """)


if __name__ == "__main__":
    main()
