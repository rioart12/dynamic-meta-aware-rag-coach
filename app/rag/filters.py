"""Strict Temporal and Patch Filters for Dynamic Meta-Aware RAG
============================================================
Enforces zero lookahead leakage and patch congruence.
"""

from datetime import datetime
from typing import Dict, Any, List
from app.config import PATCH_ORDER


def parse_date(date_str: str) -> datetime:
    """Parses date string YYYY-MM-DD."""
    return datetime.strptime(str(date_str)[:10], "%Y-%m-%d")


def is_temporally_valid(doc_date_str: str, decision_date_str: str) -> bool:
    """Checks if doc.date <= decision_date (zero future lookahead)."""
    try:
        return parse_date(doc_date_str) <= parse_date(decision_date_str)
    except Exception:
        return False


def is_same_patch(doc_patch: str, target_patch: str) -> bool:
    """Checks exact patch match."""
    return str(doc_patch) == str(target_patch)


def is_patch_compatible(doc_patch: str, target_patch: str, patch_order: List[str] = PATCH_ORDER) -> bool:
    """Checks if doc_patch <= target_patch in chronological patch sequence."""
    doc_p = str(doc_patch)
    tgt_p = str(target_patch)
    if doc_p not in patch_order or tgt_p not in patch_order:
        return True  # Permissive fallback if unindexed custom patch
    return patch_order.index(doc_p) <= patch_order.index(tgt_p)


def filter_documents(
    doc_ids: List[str],
    documents: Dict[str, Dict[str, Any]],
    decision_date_str: str,
    target_patch: str,
    patch_order: List[str] = PATCH_ORDER,
) -> List[str]:
    """Applies strict temporal filter and patch pruning."""
    dec_date = parse_date(decision_date_str)
    tgt_patch_idx = patch_order.index(target_patch) if target_patch in patch_order else 999

    valid_ids = []
    for did in doc_ids:
        doc = documents[did]
        meta = doc.get("metadata", {})
        doc_date = parse_date(meta.get("date", "2020-01-01"))
        doc_patch = str(meta.get("patch", "1.0.0"))
        doc_patch_idx = patch_order.index(doc_patch) if doc_patch in patch_order else -1

        # Strict rules: date <= decision_date AND patch <= target_patch
        if doc_date <= dec_date and doc_patch_idx <= tgt_patch_idx:
            valid_ids.append(did)

    return valid_ids
