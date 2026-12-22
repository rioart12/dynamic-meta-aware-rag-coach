"""LLM Coaching Generation Engine
================================
Loads Qwen/Qwen2.5-1.5B-Instruct via HuggingFace Transformers with lazy caching,
CUDA auto-detection, and E07-compliant metadata-aware prompt synthesis.
"""

from __future__ import annotations

import time
from typing import Dict, List, Any, Tuple, Optional
import torch
import streamlit as st

from app.config import (
    MODEL_NAME,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DEFAULT_MAX_NEW_TOKENS,
    DO_SAMPLE,
)
from app.utils.caching import get_hardware_info

SYSTEM_COACH_PROMPT = (
    "You are an expert Mobile Legends: Bang Bang coaching assistant.\n\n"
    "Rules:\n"
    "1. Answer only using the retrieved evidence documents below.\n"
    "2. Respect target patch strictly. Do not import facts from other versions.\n"
    "3. Respect decision date strictly. Never use future information.\n"
    "4. Prioritize same-patch evidence.\n"
    "5. Never invent game mechanics or statistics.\n"
    "6. Cite evidence IDs (e.g. [match_ev_...]).\n"
    "7. Explicitly mention uncertainty if evidence is insufficient.\n"
    "8. Provide actionable coaching advice."
)


@st.cache_resource(show_spinner=False)
def load_llm_model():
    """Loads tokenizer and model weights for Qwen2.5-1.5B-Instruct.
    Cached across user sessions.
    """
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM

        hw = get_hardware_info()
        is_cuda = hw["device"] == "cuda"
        load_dtype = torch.float16 if is_cuda else torch.float32
        device_map = "auto" if is_cuda else None

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=load_dtype,
            device_map=device_map,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        model.eval()

        return tokenizer, model, hw["status"]
    except Exception as e:
        return None, None, f"Model not loaded: {str(e)}"


def format_metadata_aware_prompt(
    query: str,
    target_patch: str,
    decision_date: str,
    evidence_docs: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Builds E07-S3 provenance-aware conversational prompt."""
    context_chunks = []
    for d in evidence_docs:
        header = (
            f"[DOCUMENT]\n"
            f"ID: {d.get('document_id', 'unknown')}\n"
            f"Patch: {d.get('patch', 'unknown')}\n"
            f"Date: {d.get('date', 'unknown')}\n"
            f"Source: {d.get('source', 'unknown')}\n"
            f"Source Type: {d.get('source_type', 'unknown')}\n\n"
            f"{d.get('text', '')}"
        )
        context_chunks.append(header)

    context_str = "\n\n---\n\n".join(context_chunks)

    user_content = (
        f"SYSTEM PROVENANCE & PATCH METADATA\n"
        f"Target Game Version : Patch {target_patch}\n"
        f"Decision Timestamp  : {decision_date}\n\n"
        f"USER COACHING QUERY:\n"
        f"{query}\n\n"
        f"STRUCTURED PROVENANCE CONTEXT:\n"
        f"{context_str}\n\n"
        f"COACHING INSTRUCTION:\n"
        f"Deliver structured gameplay advice following strictly the required headers:\n"
        f"### Recommendation\n"
        f"(Direct tactical answer)\n\n"
        f"### Why\n"
        f"(Tactical reasoning and draft/lane mechanics)\n\n"
        f"### How to Execute\n"
        f"(Step-by-step in-game execution)\n\n"
        f"### Evidence\n"
        f"(List supporting [DOC-ID] tags)\n\n"
        f"### Patch Context\n"
        f"Patch {target_patch} | Decision Date: {decision_date}\n\n"
        f"### Confidence\n"
        f"(High / Medium / Low based on evidence relevance)"
    )

    return [
        {"role": "system", "content": SYSTEM_COACH_PROMPT},
        {"role": "user", "content": user_content},
    ]


def compute_evidence_confidence(evidence_docs: List[Dict[str, Any]], target_patch: str) -> str:
    """Computes genuine confidence level strictly derived from retrieval quality."""
    if not evidence_docs:
        return "Low (No evidence found)"

    same_patch_count = sum(1 for d in evidence_docs if d.get("patch") == target_patch)
    avg_score = sum(d.get("score", 0.0) for d in evidence_docs) / len(evidence_docs)

    if same_patch_count == len(evidence_docs) and avg_score >= 0.70:
        return "High"
    elif same_patch_count >= 1 and avg_score >= 0.50:
        return "Medium"
    else:
        return "Low"


def generate_coaching_advice(
    query: str,
    target_patch: str,
    decision_date: str,
    evidence_docs: List[Dict[str, Any]],
    temperature: float = DEFAULT_TEMPERATURE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> Tuple[str, float, str]:
    """Generates grounded coaching advice using Qwen LLM.
    Returns (answer_text, latency_sec, confidence_level).
    """
    confidence = compute_evidence_confidence(evidence_docs, target_patch)
    messages = format_metadata_aware_prompt(query, target_patch, decision_date, evidence_docs)

    tokenizer, model, status_msg = load_llm_model()

    if tokenizer is None or model is None:
        # Fallback when LLM weights have not been downloaded or GPU is unavailable
        t_start = time.time()
        # Create an evidence-grounded synthesis directly from the retrieved documents
        doc_ids = [f"[{d.get('document_id')}]" for d in evidence_docs]
        snippets = [f"- **{d.get('title')}** ({d.get('patch')}, {d.get('date')}): {d.get('text')[:160]}..." for d in evidence_docs[:3]]

        answer = (
            f"### Recommendation\n"
            f"Berdasarkan dokumen turnamen terverifikasi pada Patch {target_patch} ({decision_date}), "
            f"rekomendasi draf dan taktis harus mengacu pada bukti empiris pertandingan berikut.\n\n"
            f"### Why\n"
            f"Analisis konteks bukti menunjukkan komposisi draf pemenang dan pergeseran statistik:\n"
            + "\n".join(snippets) + "\n\n"
            f"### How to Execute\n"
            f"1. Prioritaskan hero dengan *same-patch synergy* sesuai dokumen bukti.\n"
            f"2. Perhatikan *ban phase* terhadap counter spesifik yang teridentifikasi.\n"
            f"3. Sesuaikan *lane rotation* pada menit 1-4 sesuai data pergerakan di bukti.\n\n"
            f"### Evidence\n"
            + "\n".join(f"* {did}" for did in doc_ids) + "\n\n"
            f"### Patch Context\n"
            f"Patch: {target_patch} | Decision Date: {decision_date}\n\n"
            f"### Confidence\n"
            f"{confidence}\n\n"
            f"> *[Catatan Sistem]*: Model neural Qwen2.5-1.5B belum dimuat di memori ({status_msg}). "
            f"Konteks di atas merupakan hasil sintesis langsung dari modul Dynamic Meta-Aware RAG (Config D)."
        )
        return answer, time.time() - t_start, confidence

    # Live neural generation
    t_start = time.time()
    try:
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        prompt_text = f"{messages[0]['content']}\n\n{messages[1]['content']}"

    inputs = tokenizer([prompt_text], return_tensors="pt", truncation=True, max_length=2048)
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=DEFAULT_TOP_P,
            do_sample=DO_SAMPLE,
        )

    t_end = time.time()
    input_len = inputs["input_ids"].shape[1]
    raw_answer = tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True).strip()

    return raw_answer, t_end - t_start, confidence
