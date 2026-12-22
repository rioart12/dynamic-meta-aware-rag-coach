"""Draft and Query Validation Utilities
======================================
Enforces game rules: zero duplicate heroes, banned hero pick prevention,
and temporal date validation.
"""

from typing import List, Tuple
from datetime import datetime


def validate_draft(
    blue_picks: List[str],
    red_picks: List[str],
    bans: List[str]
) -> Tuple[bool, List[str]]:
    """Validates full competitive draft selections according to tournament rules."""
    errors = []

    # Clean whitespace and empty entries
    b_clean = [h.strip() for h in blue_picks if h and h.strip() != "None"]
    r_clean = [h.strip() for h in red_picks if h and h.strip() != "None"]
    ban_clean = [h.strip() for h in bans if h and h.strip() != "None"]

    # 1. Check duplicate picks within Blue
    if len(b_clean) != len(set(b_clean)):
        errors.append("Duplicate hero detected in Blue Team picks.")

    # 2. Check duplicate picks within Red
    if len(r_clean) != len(set(r_clean)):
        errors.append("Duplicate hero detected in Red Team picks.")

    # 3. Check duplicate picks between Blue and Red
    inter_picks = set(b_clean).intersection(set(r_clean))
    if inter_picks:
        errors.append(f"Hero picked by both Blue and Red teams: {', '.join(inter_picks)}")

    # 4. Check if any banned hero was picked
    banned_in_blue = set(b_clean).intersection(set(ban_clean))
    if banned_in_blue:
        errors.append(f"Banned hero selected in Blue picks: {', '.join(banned_in_blue)}")

    banned_in_red = set(r_clean).intersection(set(ban_clean))
    if banned_in_red:
        errors.append(f"Banned hero selected in Red picks: {', '.join(banned_in_red)}")

    is_valid = len(errors) == 0
    return is_valid, errors


def validate_decision_date(date_str: str, max_allowed: str = "2026-12-31") -> bool:
    """Validate decision date format and logical range."""
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
        max_dt = datetime.strptime(max_allowed[:10], "%Y-%m-%d")
        return dt <= max_dt
    except Exception:
        return False
