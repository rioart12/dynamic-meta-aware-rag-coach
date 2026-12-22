"""Multi-Factor Scoring and Ranking Engine (Config D)
====================================================
Computes the pre-registered combination:
Score = 0.40 * Lexical + 0.25 * Recency + 0.20 * PatchMatch + 0.15 * SourcePriority
"""

import math
from datetime import datetime
from typing import List, Dict
from app.config import (
    WEIGHT_LEXICAL,
    WEIGHT_RECENCY,
    WEIGHT_PATCH,
    WEIGHT_SOURCE,
    RECENCY_TAU_DAYS,
    SOURCE_PRIORITY_WEIGHTS,
    PATCH_ORDER,
)


def compute_recency_score(doc_date: datetime, decision_date: datetime, tau_days: float = RECENCY_TAU_DAYS) -> float:
    """Computes exponential recency decay score."""
    age_days = max(0.0, (decision_date - doc_date).total_seconds() / 86400.0)
    return math.exp(-age_days / tau_days)


def compute_patch_compatibility_score(
    doc_patch: str,
    target_patch: str,
    patch_order: List[str] = PATCH_ORDER,
) -> float:
    """Scores patch compatibility: 1.0 same patch, 0.6 immediately preceding, 0.25 older."""
    if doc_patch == target_patch:
        return 1.00

    if doc_patch not in patch_order or target_patch not in patch_order:
        return 0.50

    doc_idx = patch_order.index(doc_patch)
    tgt_idx = patch_order.index(target_patch)

    if doc_idx == tgt_idx - 1:
        return 0.60
    elif doc_idx < tgt_idx:
        return 0.25
    else:
        return 0.00  # Future patch violation


def compute_source_priority_score(
    source_type: str,
    weights: Dict[str, float] = SOURCE_PRIORITY_WEIGHTS,
) -> float:
    """Scores authority of source document."""
    return weights.get(source_type, 0.70)


def compute_multifactor_score(
    norm_lexical: float,
    recency_score: float,
    patch_score: float,
    source_score: float,
) -> float:
    """Combines the 4 normalized dimensions according to Config D."""
    return (
        WEIGHT_LEXICAL * norm_lexical
        + WEIGHT_RECENCY * recency_score
        + WEIGHT_PATCH * patch_score
        + WEIGHT_SOURCE * source_score
    )
