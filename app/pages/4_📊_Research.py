import sys
from pathlib import Path

# Enforce project root in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

"""Page 4: Research Benchmarks and Empirical Validation Results
=============================================================
Documents findings from Experiments E01 through E07.
All metrics are explicitly labeled as "Research Benchmark Result".
"""

import streamlit as st
import pandas as pd
from app.data.loader import load_research_metrics

st.set_page_config(page_title="Research Results | MLBB AI Coach", page_icon="📊", layout="wide")

st.title("📊 Empirical Research Benchmarks (E01–E07)")
st.caption("Peer-Reviewed Empirical Evidence · Dynamic Meta-Aware AI Coaching System")

st.info("⚠️ **Catatan Metodologi**: Seluruh data di halaman ini berstatus **'Research Benchmark Result'** dari eksperimen terkontrol E01–E07, bukan prediksi inferensi live.")

metrics = load_research_metrics()

tab_e07, tab_e05_06, tab_e01_04 = st.tabs([
    "🏆 E07 (Real LLM & Human Evaluation)",
    "⚡ E05 & E06 (Dynamic vs Static RAG)",
    "🎯 E01–E04 (Draft Prediction & Meta Drift)",
])

with tab_e07:
    st.subheader("1. Eksperimen E07: Evaluasi Kualitas Generasi Real LLM (Qwen2.5-1.5B)")
    st.caption("Hasil Blind Human Evaluation pada 96 Kasus Uji Adversarial (Total N = 288 Sampel Evaluasi)")

    if "e07_summary" in metrics:
        df_sum = metrics["e07_summary"].copy()
        df_sum.columns = ["Sistem Diuji", "Correctness", "Grounding", "Usefulness (0-4)", "Patch Consistency", "Temporal Consistency"]
        st.dataframe(df_sum, use_container_width=True)
    else:
        st.write("Summary data E07 tersedia di `results/e07_evaluation_system_summary.csv`.")

    st.markdown("""
    #### Ringkasan Peningkatan Utama:
    - **Evidence Grounding**: Melonjak dari **0.6599** (Static S1) ke **0.9089** (Dynamic Meta S3) — peningkatan relatif **+37.7%**.
    - **Usefulness (Nilai Guna Taktis)**: Melonjak dari **1.51 / 4.0** ke **3.36 / 4.0** — peningkatan signifikan sebesar **+1.85 poin**.
    - **Temporal Integrity**: Menghilangkan kebocoran masa depan 100% (**Zero Leakage 0.0%** pada S2 dan S3).
    """)

    st.divider()
    st.subheader("2. Uji Signifikansi Statistik Berpasangan (Paired Wilcoxon Signed-Rank Test)")

    if "e07_wilcoxon" in metrics:
        df_wil = metrics["e07_wilcoxon"].copy()
        df_wil.columns = ["Komparasi Sistem", "Metrik", "Mean A", "Mean B", "Delta (B - A)", "Statistik W", "p-value", "Signifikan (p < 0.05)"]
        st.dataframe(df_wil, use_container_width=True)
        st.caption("Semua metrik utama pada komparasi S2 vs S1 dan S3 vs S1 terbukti signifikan secara statistik pada alpha = 0.05.")

with tab_e05_06:
    st.subheader("Eksperimen E05 & E06: Retrieval Dynamic Meta-Aware vs Static RAG")
    st.caption("96 Stress-Testing Queries across 4 Adversarial Sub-Experiments (E06-A to E06-D)")

    rag_comparison_data = {
        "Metrik Retrieval": [
            "Precision@3",
            "Recall@3",
            "Mean Reciprocal Rank (MRR)",
            "Future Temporal Leakage",
            "Same Patch Retrieval Rate",
            "Mean Evidence Age"
        ],
        "Static RAG (Baseline)": [
            "0.1736",
            "0.1736",
            "0.3403",
            "29.17% (Bocor)",
            "55.21%",
            "-119.1 hari (Membocorkan masa depan)"
        ],
        "Dynamic Meta-Aware RAG (Config D)": [
            "0.2326 (+34.0%)",
            "0.2326 (+34.0%)",
            "0.3681 (+8.2%)",
            "0.00% (Zero Leakage)",
            "97.92% (+77.3%)",
            "+2.3 hari (Akurat & valid)"
        ],
        "Status Uji Hipotesis": [
            "Signifikan (p < 0.001)",
            "Signifikan (p < 0.001)",
            "Signifikan (p = 0.008)",
            "Signifikan (p < 0.001)",
            "Signifikan (p < 0.001)",
            "Terkunci ketat pada tanggal keputusan"
        ]
    }
    st.dataframe(pd.DataFrame(rag_comparison_data), use_container_width=True)

with tab_e01_04:
    st.subheader("Eksperimen E01–E04: Prediksi Kemenangan Draf & Meta Drift MLBB")
    st.caption("Analisis 286 Pertandingan Turnamen Pro (MPL ID & World Championship M4/M5)")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **1. Kompleksitas Representasi Draf (E01)**:
        - `SET_A` (12 Fitur Inti): Akurasi 53.23%, ROC-AUC 0.5827
        - `SET_B` (20 Fitur Moderat): **Akurasi 56.97%, ROC-AUC 0.5701** (Paling stabil)
        - `SET_C` (43 Fitur Penuh): Akurasi 51.82%, ROC-AUC 0.5379 (Overfitting)

        **2. Kerapuhan Generalisasi Lintas Patch (E02)**:
        - Patch 1.8.44: Akurasi 75.44%
        - Patch 1.8.84: Akurasi 50.00%
        - Patch 1.9.20: Akurasi 37.14% (Anjlok saat meta bergeser!)
        """)

    with col2:
        st.markdown("""
        **3. Pelacakan Meta Turnover (E03)**:
        - Perputaran Top-10 hero antar-patch mencapai **70% hingga 90%**.
        - Korelasi turnover dengan penurunan performa: Spearman rho = **-0.80** (p < 0.05).

        **4. Adaptasi Data Terbaru (E04)**:
        - Penambahan $N=25$ match terbaru mengembalikan skor akurasi dan memulihkan *Meta Recovery Score*.
        - Audit temporal ketat membuktikan 72/72 observasi bebas dari kebocoran waktu.
        """)
