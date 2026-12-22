"""Data metadata and domain dictionaries for MLBB
"""

ROLES = ["Tank", "Fighter", "Assassin", "Mage", "Marksman", "Support"]
LANES = ["Roam", "EXP", "Mid", "Gold", "Jungle"]
TIER_WEIGHTS = {"S": 5.0, "A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0, "Unranked": 1.0}

QUERY_CATEGORIES = [
    "Draft Recommendation",
    "Counter Recommendation",
    "Lane Matchup",
    "Patch Adaptation",
    "Team Composition",
    "Meta Change Explanation",
]
