import sys
from pathlib import Path

# Enforce project root in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

"""Page 3: Conversational AI Coach with Dynamic Meta-Aware RAG
===========================================================
Integrates patch/date-constrained retrieval, Qwen LLM generation,
expandable evidence cards, and complete audit provenance.
"""

from datetime import datetime
import streamlit as st
import pandas as pd

from app.config import (
    PATCH_ORDER,
    DEFAULT_PATCH,
    DEFAULT_DATE,
    DEMO_TEST_CASES,
    DEFAULT_TEMPERATURE,
    DEFAULT_MAX_NEW_TOKENS,
    MODEL_NAME,
)
from app.rag.retriever import retrieve_coaching_evidence
from app.models.llm_model import generate_coaching_advice
from app.rag.provenance import record_provenance_trace
from app.utils.caching import get_hardware_info

st.set_page_config(page_title="AI Coach | MLBB AI Coach", page_icon="🧠", layout="wide")

st.title("🧠 Conversational AI Coach (Dynamic Meta-Aware RAG)")
st.caption("Grounded Tactical Reasoning · Powered by Qwen2.5-1.5B & Config D Retrieval")

# Sidebar: Patch & Date Selector Controls
with st.sidebar:
    st.header("🎯 Context & Constraints")
    target_patch = st.selectbox(
        "Target Game Patch:",
        PATCH_ORDER,
        index=PATCH_ORDER.index(DEFAULT_PATCH),
        help="Model hanya akan membaca bukti turnamen dan mekanik yang sesuai dengan versi patch ini.",
    )

    decision_date_obj = st.date_input(
        "Decision Cutoff Date:",
        value=datetime.strptime(DEFAULT_DATE, "%Y-%m-%d"),
        min_value=datetime(2022, 1, 1),
        max_value=datetime(2026, 12, 31),
        help="Semua bukti setelah tanggal ini dilarang keras untuk mencegah kebocoran masa depan (Zero Leakage).",
    )
    decision_date = decision_date_obj.strftime("%Y-%m-%d")

    top_k = st.slider("Jumlah Bukti (Top-K):", min_value=1, max_value=5, value=3)

    st.divider()
    st.header("⚡ Preset Kasus Uji Turnamen")
    preset_choice = st.selectbox(
        "Pilih Contoh Pertanyaan Terverifikasi:",
        ["-- Manual Input --"] + [f"{c['category']}: {c['query'][:45]}..." for c in DEMO_TEST_CASES],
    )

    if preset_choice != "-- Manual Input --":
        matched = next(c for c in DEMO_TEST_CASES if c["category"] in preset_choice)
        st.session_state["preset_q"] = matched["query"]
        st.session_state["preset_p"] = matched["patch"]
        st.session_state["preset_d"] = matched["date"]

st.info(f"📌 **Konteks Aktif**: Target Patch: **{target_patch}** | Decision Cutoff Date: **{decision_date}**")

# Query Input
default_q = st.session_state.get("preset_q", "Rekomendasi roamer tier-S untuk melawan Nolan jungle pada fase kedua draft M5 patch 1.8.44")
user_query = st.text_area(
    "💬 Ajukan Pertanyaan Taktis / Drafting Coaching:",
    value=default_q,
    height=80,
    placeholder="Misal: Siapa counter Claude di gold lane? atau Bagaimana rotasi melawan Nolan jungle?",
)

c_run, c_mode, _ = st.columns([2, 3, 3])
with c_run:
    btn_ask = st.button("🚀 Dapatkan Rekomendasi Coaching", type="primary", use_container_width=True)
with c_mode:
    use_dyn_filter = st.checkbox("Gunakan Dynamic Meta-Aware Filter (Rekomendasi Riset)", value=True)

if btn_ask and user_query.strip():
    with st.spinner("Menjalankan retrieval bukti turnamen faktual..."):
        evidence_docs, ret_time = retrieve_coaching_evidence(
            query=user_query,
            target_patch=target_patch,
            decision_date_str=decision_date,
            top_k=top_k,
            use_dynamic_filters=use_dyn_filter,
        )

    if not evidence_docs:
        st.warning("⚠️ Tidak ada dokumen bukti yang lolos filter tanggal dan patch yang ditentukan. Cobalah melonggarkan tanggal atau memilih patch yang sesuai.")
    else:
        # Layout 2 kolom: Jawaban AI di kiri, Bukti Faktual di kanan
        col_ans, col_ev = st.columns([3, 2])

        with col_ans:
            st.subheader("📋 Rekomendasi AI Coach")
            with st.spinner("Memproses penalaran taktis berbasis bukti..."):
                answer_text, gen_time, confidence = generate_coaching_advice(
                    query=user_query,
                    target_patch=target_patch,
                    decision_date=decision_date,
                    evidence_docs=evidence_docs,
                )

            st.markdown(answer_text)

            # Metadata Info Box
            st.caption(f"⏱️ Retrieval Latency: **{ret_time:.3f}s** | Generation Latency: **{gen_time:.3f}s** | Model: **{MODEL_NAME}**")

            # Record provenance trace
            record_provenance_trace(
                query=user_query,
                target_patch=target_patch,
                decision_date=decision_date,
                retrieved_docs=evidence_docs,
                llm_answer=answer_text,
                model_name=MODEL_NAME,
                retrieval_time_sec=ret_time,
                generation_time_sec=gen_time,
            )

        with col_ev:
            st.subheader("📚 Dokumen Bukti Pendukung (Top-K)")
            st.caption(f"Ditemukan {len(evidence_docs)} bukti yang relevan dan lolos penapisan:")

            for doc in evidence_docs:
                # Validation Badges
                badge_patch = "✅ Same Patch" if doc["is_same_patch"] else "⚠️ Preceding Patch"
                badge_date = "✅ Valid Date" if doc["is_valid_date"] else "❌ Lookahead Leak"

                with st.expander(f"📄 [{doc['rank']}] {doc['title']} (Score: {doc['score']:.3f})", expanded=(doc["rank"] == 1)):
                    st.markdown(f"**Document ID**: `{doc['document_id']}`")
                    st.markdown(f"**Patch**: `{doc['patch']}` ({badge_patch}) | **Tanggal**: `{doc['date']}` ({badge_date})")
                    st.markdown(f"**Sumber**: `{doc['source']}` ({doc['source_type']})")
                    st.markdown("---")
                    st.markdown(f"**Isi Bukti**:\n{doc['text']}")

# Audit Provenance Trace History
if "provenance_history" in st.session_state and st.session_state.provenance_history:
    st.divider()
    with st.expander("🕵️ Riwayat Audit Jejak Sistem (Lineage & Provenance Log)", expanded=False):
        st.dataframe(pd.DataFrame(st.session_state.provenance_history), use_container_width=True)
