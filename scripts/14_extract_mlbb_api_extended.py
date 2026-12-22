"""Tahap 5: MLBB-API Repository Deep Extraction
================================================
Mengekstrak seluruh data turnamen, seri, pertandingan, dan draft dari repositori lokal MLBB-API
dan menormalisasikannya ke format tabular standar.

Output:
- mlbb_dynamic_dataset/processed/pro_matches_extended.csv
- mlbb_dynamic_dataset/processed/pro_drafts_extended.csv
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import pandas as pd

# ============================================================
# PATHS & LOGGING
# ============================================================
BASE_DIR = Path(".")
RAW_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "raw" / "mlbb_api"
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("MLBBApiExtractor")


def extract_mlbb_api_matches() -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("Extracting structured matches from MLBB-API repository...")

    # Load canonical hero meta for name resolution
    df_hero = pd.read_csv(PROCESSED_DIR / "hero_meta.csv")
    hero_id_to_name = {row["hero_id"]: row["hero_name"] for _, row in df_hero.iterrows()}

    # Load teams mapping
    teams_path = RAW_DIR / "esports" / "teams" / "teams.json"
    teams_map = {}
    if teams_path.exists():
        t_data = json.load(open(teams_path, encoding="utf-8")).get("data", [])
        for t in t_data:
            teams_map[t["team_id"]] = t.get("name", t["team_id"]).title()

    # Load tournaments mapping
    tourn_path = RAW_DIR / "esports" / "tournaments" / "tournaments.json"
    tourn_map = {}
    if tourn_path.exists():
        tn_data = json.load(open(tourn_path, encoding="utf-8")).get("data", [])
        for tn in tn_data:
            tourn_map[tn["tournament_id"]] = tn.get("name", tn["tournament_id"])

    # Load series mapping
    series_path = RAW_DIR / "esports" / "matches" / "series.json"
    series_map = {}
    if series_path.exists():
        s_data = json.load(open(series_path, encoding="utf-8")).get("data", [])
        for s in s_data:
            series_map[s["series_id"]] = s

    # Load M5 matches
    matches_path = RAW_DIR / "esports" / "matches" / "m5_knockout_matches.json"
    matches_data = []
    if matches_path.exists():
        matches_data = json.load(open(matches_path, encoding="utf-8")).get("data", [])

    match_rows = []
    draft_rows = []

    for m in matches_data:
        mid = m.get("match_id")
        sid = m.get("series_id")
        tid = m.get("tournament_id")
        tname = tourn_map.get(tid, "M5 World Championship")
        s_info = series_map.get(sid, {})

        b_id = m.get("blue_side")
        r_id = m.get("red_side")
        w_id = m.get("winner_team_id")

        b_name = teams_map.get(b_id, b_id)
        r_name = teams_map.get(r_id, r_id)
        w_name = teams_map.get(w_id, w_id)
        w_side = "blue" if w_id == b_id else "red"

        draft_actions = m.get("draft", [])
        b_picks, r_picks = [], []
        b_bans, r_bans = [], []

        for act in draft_actions:
            h_id = act.get("hero_id")
            h_name = hero_id_to_name.get(h_id, h_id)
            act_type = act.get("type")
            t_id = act.get("team_id")
            act_order = act.get("action")
            phase = act.get("phase")

            team_side = "blue" if t_id == b_id else "red"
            is_winner = 1 if t_id == w_id else 0

            draft_rows.append({
                "match_id": mid,
                "action_order": act_order,
                "phase": phase,
                "action_type": act_type,
                "team_side": team_side,
                "team_name": teams_map.get(t_id, t_id),
                "hero_name": h_name,
                "hero_id": h_id,
                "is_team_winner": is_winner,
                "patch_version": m.get("patch", "1.8.44"),
                "tournament_name": tname,
                "source": "MLBB-API",
            })

            if act_type == "pick":
                if t_id == b_id:
                    b_picks.append(h_name)
                else:
                    r_picks.append(h_name)
            elif act_type == "ban":
                if t_id == b_id:
                    b_bans.append(h_name)
                else:
                    r_bans.append(h_name)

        is_complete = len(b_picks) == 5 and len(r_picks) == 5

        match_rows.append({
            "match_id": mid,
            "series_id": sid,
            "series_format": s_info.get("format", "BO5"),
            "tournament_id": tid,
            "tournament_name": tname,
            "season": 5,
            "stage": m.get("stage"),
            "game_number": m.get("game_number"),
            "date": m.get("date"),
            "date_iso": m.get("date_iso")[:10] if m.get("date_iso") else "2023-12-10",
            "patch_version": m.get("patch", "1.8.44"),
            "duration_seconds": m.get("duration_seconds"),
            "duration_str": m.get("duration_str"),
            "blue_team_name": b_name,
            "red_team_name": r_name,
            "winner_team_name": w_name,
            "winner_side": w_side,
            "is_blue_win": 1 if w_side == "blue" else 0,
            "blue_pick_1": b_picks[0] if len(b_picks) > 0 else "",
            "blue_pick_2": b_picks[1] if len(b_picks) > 1 else "",
            "blue_pick_3": b_picks[2] if len(b_picks) > 2 else "",
            "blue_pick_4": b_picks[3] if len(b_picks) > 3 else "",
            "blue_pick_5": b_picks[4] if len(b_picks) > 4 else "",
            "red_pick_1": r_picks[0] if len(r_picks) > 0 else "",
            "red_pick_2": r_picks[1] if len(r_picks) > 1 else "",
            "red_pick_3": r_picks[2] if len(r_picks) > 2 else "",
            "red_pick_4": r_picks[3] if len(r_picks) > 3 else "",
            "red_pick_5": r_picks[4] if len(r_picks) > 4 else "",
            "blue_picks": ";".join(b_picks),
            "red_picks": ";".join(r_picks),
            "blue_bans": ";".join(b_bans),
            "red_bans": ";".join(r_bans),
            "draft_complete": is_complete,
            "vod_url": m.get("vod_url", ""),
            "source": "MLBB-API",
            "source_url": "https://github.com/sukirman1901/MLBB-API",
        })

    df_m = pd.DataFrame(match_rows)
    df_d = pd.DataFrame(draft_rows)

    out_m = PROCESSED_DIR / "pro_matches_extended.csv"
    out_d = PROCESSED_DIR / "pro_drafts_extended.csv"

    df_m.to_csv(out_m, index=False, encoding="utf-8")
    df_d.to_csv(out_d, index=False, encoding="utf-8")

    logger.info("Saved extended pro matches from MLBB-API: %s (%d matches)", out_m, len(df_m))
    logger.info("Saved extended pro drafts from MLBB-API: %s (%d actions)", out_d, len(df_d))
    return df_m, df_d


def main():
    print()
    print("=" * 70)
    print("TAHAP 5: MLBB-API DEEP EXTRACTION")
    print("=" * 70)
    print()

    df_m, df_d = extract_mlbb_api_matches()

    print(f"Matches Extracted from MLBB-API : {len(df_m)}")
    print(f"Drafts Extracted from MLBB-API  : {len(df_d)}")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
