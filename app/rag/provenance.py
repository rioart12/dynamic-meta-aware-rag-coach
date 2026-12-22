"""Audit Traceability and Provenance Tracker
============================================
Logs end-to-end lineage: Query -> Retrieved Evidence -> Prompt -> LLM Answer.
"""

from datetime import datetime
from typing import Dict, List, Any
import streamlit as st


def record_provenance_trace(
    query: str,
    target_patch: str,
    decision_date: str,
    retrieved_docs: List[Dict[str, Any]],
    llm_answer: str,
    model_name: str,
    retrieval_time_sec: float,
    generation_time_sec: float,
) -> Dict[str, Any]:
    """Appends a trace record to session state and returns the trace entry."""
    trace_entry = {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "query": query,
        "target_patch": target_patch,
        "decision_date": decision_date,
        "retrieved_document_ids": [d.get("document_id") for d in retrieved_docs],
        "evidence_titles": [d.get("title") for d in retrieved_docs],
        "evidence_patches": [d.get("patch") for d in retrieved_docs],
        "evidence_dates": [d.get("date") for d in retrieved_docs],
        "model_name": model_name,
        "retrieval_latency_sec": round(retrieval_time_sec, 3),
        "generation_latency_sec": round(generation_time_sec, 3),
        "total_latency_sec": round(retrieval_time_sec + generation_time_sec, 3),
        "answer_snippet": llm_answer[:200] + "..." if len(llm_answer) > 200 else llm_answer,
    }

    if "provenance_history" not in st.session_state:
        st.session_state.provenance_history = []

    st.session_state.provenance_history.append(trace_entry)
    return trace_entry
