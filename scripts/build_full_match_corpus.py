"""Build Full Pro Match Evidence Documents
=======================================
Reads all 286 matches from mlbb_dynamic_dataset/processed/matches_extended.csv
and generates structured JSON documents in:
- mlbb_dynamic_dataset/rag_documents/pro_match_evidence/
- rag_documents/pro_match_evidence/
Preserving full metadata provenance (tournament, match_id, season, patch, date, etc.).
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
TARGET_DIRS = [
    BASE_DIR / "mlbb_dynamic_dataset" / "rag_documents" / "pro_match_evidence",
    BASE_DIR / "rag_documents" / "pro_match_evidence",
]


def main():
    df = pd.read_csv(DATA_DIR / "matches_extended.csv")
    print(f"Total matches in matches_extended.csv: {len(df)}")

    for tdir in TARGET_DIRS:
        tdir.mkdir(parents=True, exist_ok=True)

    count = 0
    for _, row in df.iterrows():
        mid = str(row["match_id"])
        tourn = str(row["tournament_name"])
        stage = str(row.get("stage", "Regular"))
        s_fmt = str(row.get("series_format", "BO3"))
        g_num = str(row.get("game_number", 1))
        w_side = str(row.get("winner_side", "BLUE")).upper()
        w_team = str(row.get("winner_team_name", "Winner"))
        b_team = str(row.get("blue_team_name", "Blue Team"))
        r_team = str(row.get("red_team_name", "Red Team"))
        dur_str = str(row.get("duration_str", "15:00"))
        dur_sec = str(row.get("duration_seconds", 900))
        patch_ver = str(row["patch_version"])
        date_str = str(row["date_iso"])[:10] if pd.notnull(row.get("date_iso")) else "2023-12-10"

        blue_p = str(row.get("blue_picks", "")).replace(";", ", ")
        red_p = str(row.get("red_picks", "")).replace(";", ", ")
        blue_b = str(row.get("blue_bans", "")).replace(";", ", ")
        red_b = str(row.get("red_bans", "")).replace(";", ", ")
        winning_draft = blue_p if w_side == "BLUE" else red_p

        content = (
            f"Competitive Tournament Match Evidence: {mid}\n"
            f"Tournament: {tourn} ({stage}) | Format: {s_fmt} (Game {g_num})\n"
            f"Date: {date_str} | Patch: {patch_ver}\n"
            f"Duration: {dur_str} ({dur_sec} seconds)\n"
            f"Blue Side Team: {b_team}\n"
            f"  - Blue Picks: {blue_p}\n"
            f"  - Blue Bans : {blue_b}\n"
            f"Red Side Team: {r_team}\n"
            f"  - Red Picks : {red_p}\n"
            f"  - Red Bans  : {red_b}\n"
            f"Result: {w_side} Side Victory ({w_team} won)\n"
            f"Key Observation: {w_team} won on {w_side} side executing the draft [{winning_draft}].\n"
        )

        doc = {
            "metadata": {
                "source": "matches_extended.csv",
                "patch": patch_ver,
                "date": date_str,
                "hero": "MULTIPLE",
                "source_type": "esports_match_record",
                "document_type": "pro_match_evidence",
                "winner_side": w_side,
                "tournament": tourn,
                "match_id": mid,
                "season": str(row.get("season", "2023-2024")),
                "blue_team": b_team,
                "red_team": r_team,
                "blue_picks": blue_p,
                "red_picks": red_p,
            },
            "document_id": f"match_ev_{mid}",
            "title": f"Match Evidence: {mid} ({w_side} Win)",
            "text": content,
        }

        for tdir in TARGET_DIRS:
            fname = tdir / f"match_{mid}.json"
            fname.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        count += 1

    print(f"Successfully generated {count} match evidence documents in both target directories.")

    # Update manifest
    for base_rag in [BASE_DIR / "mlbb_dynamic_dataset" / "rag_documents", BASE_DIR / "rag_documents"]:
        hero_count = len(list((base_rag / "hero_knowledge").glob("*.json")))
        patch_count = len(list((base_rag / "patch_changes").glob("*.json")))
        drift_count = len(list((base_rag / "meta_drift").glob("*.json")))
        match_count = len(list((base_rag / "pro_match_evidence").glob("*.json")))
        tot = hero_count + patch_count + drift_count + match_count
        manifest = {
            "manifest_name": "MLBB Dynamic RAG Document Corpus",
            "total_documents": tot,
            "categories": {
                "hero_knowledge": hero_count,
                "patch_changes": patch_count,
                "meta_drift": drift_count,
                "pro_match_evidence": match_count,
            },
        }
        (base_rag / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Manifest updated for {base_rag}: Total docs = {tot}")


if __name__ == "__main__":
    main()
