"""Tahap 4: Sequential Draft State Builder
==========================================
Mengubah format log event drafts.csv menjadi representasi state per turn (1..20).
Memungkinkan rekonstruksi tepat kondisi draft pada setiap turn:
- Hero yang sudah di-pick oleh Blue
- Hero yang sudah di-pick oleh Red
- Hero yang sudah di-ban oleh Blue
- Hero yang sudah di-ban oleh Red
- Hero pool yang masih tersedia (available_heroes)
- Keputusan aksi pada turn saat ini (Current Action & Hero)

Output: mlbb_dynamic_dataset/processed/draft_states.csv
(TIDAK melakukan training model).
"""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd

# ============================================================
# PATHS & LOGGING
# ============================================================
BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("DraftStateBuilder")


def build_draft_states() -> pd.DataFrame:
    logger.info("Loading drafts.csv and matches.csv...")
    df_drafts = pd.read_csv(DATA_DIR / "drafts.csv")
    df_matches = pd.read_csv(DATA_DIR / "matches.csv")
    df_heroes = pd.read_csv(DATA_DIR / "hero_meta.csv")

    all_canonical_heroes = set(df_heroes["hero_name"].dropna())
    total_canonical_count = len(all_canonical_heroes)

    # Map match_id to match level metadata (patch, is_blue_win, tournament)
    match_meta = df_matches.set_index("match_id").to_dict(orient="index")

    state_rows = []

    # Process match by match
    for match_id, group in df_drafts.groupby("match_id", sort=False):
        group_sorted = group.sort_values(by="action_order")
        m_info = match_meta.get(match_id, {})

        blue_picks = []
        red_picks = []
        blue_bans = []
        red_bans = []
        unavailable_heroes = set()

        for _, act in group_sorted.iterrows():
            turn = int(act["action_order"])
            phase = int(act["phase"])
            side = act["team_side"]
            act_type = act["action_type"]
            hero = act["hero_name"]
            hero_id = act["hero_id"]
            role = act["hero_role"]

            # State BEFORE the action takes effect
            state_blue_picks = list(blue_picks)
            state_red_picks = list(red_picks)
            state_blue_bans = list(blue_bans)
            state_red_bans = list(red_bans)

            available_count = total_canonical_count - len(unavailable_heroes)

            state_rows.append({
                "match_id": match_id,
                "turn": turn,
                "phase": phase,
                "acting_side": side,
                "action_type": act_type,
                "selected_hero": hero,
                "selected_hero_id": hero_id,
                "selected_hero_role": role,
                "blue_picks_count": len(state_blue_picks),
                "red_picks_count": len(state_red_picks),
                "blue_bans_count": len(state_blue_bans),
                "red_bans_count": len(state_red_bans),
                "blue_picks": ";".join(state_blue_picks),
                "red_picks": ";".join(state_red_picks),
                "blue_bans": ";".join(state_blue_bans),
                "red_bans": ";".join(state_red_bans),
                "available_heroes_count": available_count,
                "patch_version": act.get("patch_version", m_info.get("patch_version", "1.8.44")),
                "tournament_name": m_info.get("tournament_name", "M5 World Championship"),
                "is_blue_win": m_info.get("is_blue_win", 0),
            })

            # Update state with the newly chosen hero
            unavailable_heroes.add(hero)
            if act_type == "pick":
                if side == "blue":
                    blue_picks.append(hero)
                else:
                    red_picks.append(hero)
            elif act_type == "ban":
                if side == "blue":
                    blue_bans.append(hero)
                else:
                    red_bans.append(hero)

    df_states = pd.DataFrame(state_rows)
    logger.info("Constructed %d draft state records across %d matches.", len(df_states), df_drafts["match_id"].nunique())
    return df_states


def main():
    print()
    print("=" * 70)
    print("TAHAP 4: SEQUENTIAL DRAFT STATE BUILDER")
    print("=" * 70)
    print()

    df_states = build_draft_states()
    out_path = DATA_DIR / "draft_states.csv"
    df_states.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved draft states dataset: %s (%d rows)", out_path, len(df_states))

    # Demonstrate exact state reconstruction at Turn 7 (first pick)
    sample_turn7 = df_states[df_states["turn"] == 7].iloc[0]
    print()
    print("RECONSTRUCTED STATE SAMPLE: TURN 7 (FIRST PICK)")
    print("-" * 70)
    print(f"Match ID        : {sample_turn7['match_id']}")
    print(f"Turn            : {sample_turn7['turn']} (Phase {sample_turn7['phase']})")
    print(f"Acting Side     : {sample_turn7['acting_side'].upper()} ({sample_turn7['action_type'].upper()})")
    print(f"Selected Hero   : {sample_turn7['selected_hero']} ({sample_turn7['selected_hero_role']})")
    print(f"Blue Bans Prior : [{sample_turn7['blue_bans']}]")
    print(f"Red Bans Prior  : [{sample_turn7['red_bans']}]")
    print(f"Blue Picks Prior: [{sample_turn7['blue_picks']}]")
    print(f"Red Picks Prior : [{sample_turn7['red_picks']}]")
    print(f"Available Pool  : {sample_turn7['available_heroes_count']} heroes")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
