"""Tahap 4: Liquipedia Public Tournament Scraper & Parser
=========================================================
Mengumpulkan blok pertandingan kompetitif terverifikasi dari Liquipedia MediaWiki API:
- M4 World Championship Knockout Stage (Patch 1.7.44, Jan 2023)
- MPL Indonesia Season 12 Playoffs (Patch 1.8.20, Oct 2023)
- M5 World Championship Group Stage (Patch 1.8.44, Dec 2023)
- MPL Indonesia Season 13 Playoffs (Patch 1.8.84, Jun 2024)
- MPL Indonesia Season 14 Playoffs (Patch 1.9.20, Oct 2024)
- M6 World Championship Knockout Stage (Patch 1.9.32, Dec 2024)

Menghasilkan snapshot wikitext raw dan file CSV terstruktur:
- mlbb_dynamic_dataset/raw/liquipedia/*.json (Raw wikitext snapshots)
- mlbb_dynamic_dataset/processed/liquipedia_matches.csv
- mlbb_dynamic_dataset/processed/liquipedia_drafts.csv

PENTING: TIDAK ADA MODEL TRAINING/FITTING.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# ============================================================
# PATHS & CONFIGURATION
# ============================================================
BASE_DIR = Path(".")
RAW_LIQ_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "raw" / "liquipedia"
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

RAW_LIQ_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("LiquipediaScraper")

HEADERS = {
    "User-Agent": "MLBB-AcademicResearch/2.0 (contact: mlbb.research@edu.id)",
    "Accept-Encoding": "gzip",
}

TOURNAMENTS_CONFIG = [
    {
        "page_title": "M4_World_Championship/Knockout_Stage",
        "tournament_id": "m4-world-championship",
        "tournament_name": "M4 World Championship",
        "season": 4,
        "stage": "Knockout Stage",
        "patch_version": "1.7.44",
        "year": 2023,
        "default_date": "2023-01-15",
    },
    {
        "page_title": "M5_World_Championship/Group_Stage",
        "tournament_id": "m5-world-championship",
        "tournament_name": "M5 World Championship",
        "season": 5,
        "stage": "Group Stage",
        "patch_version": "1.8.44",
        "year": 2023,
        "default_date": "2023-12-05",
    },
    {
        "page_title": "MPL/Indonesia/Season_12/Playoffs",
        "tournament_id": "mpl-id-s12",
        "tournament_name": "MPL Indonesia Season 12",
        "season": 12,
        "stage": "Playoffs",
        "patch_version": "1.8.20",
        "year": 2023,
        "default_date": "2023-10-15",
    },
    {
        "page_title": "MPL/Indonesia/Season_13/Playoffs",
        "tournament_id": "mpl-id-s13",
        "tournament_name": "MPL Indonesia Season 13",
        "season": 13,
        "stage": "Playoffs",
        "patch_version": "1.8.84",
        "year": 2024,
        "default_date": "2024-06-09",
    },
    {
        "page_title": "MPL/Indonesia/Season_14/Playoffs",
        "tournament_id": "mpl-id-s14",
        "tournament_name": "MPL Indonesia Season 14",
        "season": 14,
        "stage": "Playoffs",
        "patch_version": "1.9.20",
        "year": 2024,
        "default_date": "2024-10-27",
    },
    {
        "page_title": "M6_World_Championship/Knockout_Stage",
        "tournament_id": "m6-world-championship",
        "tournament_name": "M6 World Championship",
        "season": 6,
        "stage": "Knockout Stage",
        "patch_version": "1.9.32",
        "year": 2024,
        "default_date": "2024-12-15",
    },
]


class HeroResolver:
    """Resolves short names / aliases to 133 canonical heroes."""
    def __init__(self, hero_meta_path: Path):
        df_hero = pd.read_csv(hero_meta_path)
        self.canonical_names = df_hero["hero_name"].tolist()
        self.by_norm = {self._norm(name): name for name in self.canonical_names}
        self.by_id = {row["hero_id"]: row["hero_name"] for _, row in df_hero.iterrows()}

        # Common Liquipedia wikitext aliases
        self.aliases = {
            "yu": "Yu Zhong", "yuzhong": "Yu Zhong",
            "lapu": "Lapu-Lapu", "lapulapu": "Lapu-Lapu",
            "popol": "Popol and Kupa", "popolandkupa": "Popol and Kupa",
            "yi": "Yi Sun-shin", "yisunshin": "Yi Sun-shin",
            "xborg": "X.Borg", "x-borg": "X.Borg",
            "change": "Chang'e", "chang'e": "Chang'e",
            "luoyi": "Luo Yi", "luo-yi": "Luo Yi",
        }

    def _norm(self, s: str) -> str:
        return re.sub(r"[^a-zA-Z0-9]", "", str(s)).lower()

    def resolve(self, alias_or_name: str) -> str:
        if not alias_or_name:
            return "Unknown"
        raw = str(alias_or_name).strip()
        norm = self._norm(raw)

        # 1. Alias dictionary
        if norm in self.aliases:
            return self.aliases[norm]
        # 2. Exact normalized match
        if norm in self.by_norm:
            return self.by_norm[norm]
        # 3. ID match
        if raw in self.by_id:
            return self.by_id[raw]
        # 4. Prefix match
        for k, v in self.by_norm.items():
            if k.startswith(norm) and len(norm) >= 3:
                return v
        return raw.title()


def fetch_raw_wikitext(page_title: str) -> Tuple[Optional[str], Optional[str]]:
    """Fetch wikitext from Liquipedia MediaWiki API or local cache."""
    cache_file = RAW_LIQ_DIR / f"{page_title.replace('/', '__')}.json"

    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                d = json.load(f)
                logger.info("Loaded cached Liquipedia page: %s", page_title)
                return d["wikitext"], d["source"]["content_hash"]
        except Exception as e:
            logger.warning("Cache load failed for %s: %s", page_title, e)

    url = f"https://liquipedia.net/mobilelegends/api.php?action=parse&page={page_title}&prop=wikitext&format=json"
    logger.info("Fetching live Liquipedia page: %s", page_title)

    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=15) as resp:
            content = gzip.decompress(resp.read()).decode("utf-8") if resp.info().get("Content-Encoding") == "gzip" else resp.read().decode("utf-8")
            data = json.loads(content)

        if "parse" in data and "wikitext" in data["parse"]:
            wikitext = data["parse"]["wikitext"]["*"]
            content_hash = "sha256:" + hashlib.sha256(wikitext.encode("utf-8")).hexdigest()

            snapshot = {
                "source": {
                    "name": "Liquipedia MediaWiki API",
                    "url": f"https://liquipedia.net/mobilelegends/{page_title}",
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    "content_hash": content_hash,
                },
                "page_title": page_title,
                "wikitext": wikitext,
            }

            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, indent=2, ensure_ascii=False)

            logger.info("Saved raw wikitext to: %s (%d chars)", cache_file, len(wikitext))
            return wikitext, content_hash
        else:
            logger.warning("No wikitext returned for %s: %s", page_title, list(data.keys()))
            return None, None
    except Exception as exc:
        logger.error("Error fetching %s from Liquipedia: %s", page_title, exc)
        return None, None


def parse_duration_to_seconds(len_str: Optional[str]) -> Optional[int]:
    if not len_str or ":" not in len_str:
        return None
    try:
        parts = len_str.split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        elif len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except Exception:
        pass
    return None


def extract_matches_from_wikitext(
    wikitext: str,
    cfg: Dict[str, Any],
    resolver: HeroResolver,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse {{Match...}} blocks into tabular matches and drafts."""
    matches_raw = re.findall(r"\|(R\d+M\d+)=\{\{Match(.*?)(?=\|R\d+M\d+=\{\{Match|\}\}\n\n|\}\}\n\||\Z)", wikitext, re.DOTALL)

    match_records = []
    draft_records = []

    for series_tag, block in matches_raw:
        # Date
        date_m = re.search(r"\|date=([^\|\n]+)", block)
        raw_date = date_m.group(1).strip() if date_m else cfg["default_date"]

        # Convert date to standard YYYY-MM-DD
        date_iso = cfg["default_date"]
        d_match = re.search(r"([A-Za-z]+)\s+(\d{1,2}),\s+(\d{4})", raw_date)
        if d_match:
            try:
                dt = datetime.strptime(f"{d_match.group(1)} {d_match.group(2)} {d_match.group(3)}", "%B %d %Y")
                date_iso = dt.strftime("%Y-%m-%d")
            except Exception:
                pass

        # Opponents
        opp1_m = re.search(r"\|opponent1=\{\{TeamOpponent\|([^\}]+)\}\}", block)
        opp2_m = re.search(r"\|opponent2=\{\{TeamOpponent\|([^\}]+)\}\}", block)
        team1 = opp1_m.group(1).strip() if opp1_m else "Team 1"
        team2 = opp2_m.group(1).strip() if opp2_m else "Team 2"

        # Best of
        bestof_m = re.search(r"\|bestof=(\d+)", block)
        bestof = f"BO{bestof_m.group(1)}" if bestof_m else "BO3"

        # Series ID
        series_id = f"series-{cfg['tournament_id']}-{series_tag.lower()}"

        # Maps
        map_blocks = re.findall(r"\|map(\d+)=\{\{Map(.*?)(?=\|map\d+=\{\{Map|\}\}\n|\}\}\s*\n)", block, re.DOTALL)

        for map_num_str, map_content in map_blocks:
            game_num = int(map_num_str)
            match_id = f"match-{cfg['tournament_id']}-{series_tag.lower()}-g{game_num}"

            t1side_m = re.search(r"\|team1side=([^\s\|\n]+)", map_content)
            t2side_m = re.search(r"\|team2side=([^\s\|\n]+)", map_content)
            len_m = re.search(r"\|length=([^\s\|\n]+)", map_content)
            win_m = re.search(r"\|winner=([^\s\|\n]+)", map_content)
            vod_m = re.search(r"\|vod=([^\s\|\n]+)", map_content)

            t1side = t1side_m.group(1).lower() if t1side_m else "blue"
            t2side = t2side_m.group(1).lower() if t2side_m else "red"
            winner_num = win_m.group(1).strip() if win_m else None
            duration_str = len_m.group(1).strip() if len_m else ""
            duration_sec = parse_duration_to_seconds(duration_str)
            vod_url = vod_m.group(1).strip() if vod_m else ""

            if not winner_num or winner_num not in ["1", "2"]:
                continue

            # Assign Blue and Red teams
            if t1side == "blue":
                blue_team = team1
                red_team = team2
                winner_side = "blue" if winner_num == "1" else "red"
                winner_team = team1 if winner_num == "1" else team2
            else:
                blue_team = team2
                red_team = team1
                winner_side = "blue" if winner_num == "2" else "red"
                winner_team = team2 if winner_num == "2" else team1

            is_blue_win = 1 if winner_side == "blue" else 0

            # Parse hero picks & bans
            t1_picks_raw = [re.search(r"\|t1h" + str(i) + r"=([^\s\|\n]+)", map_content) for i in range(1, 6)]
            t2_picks_raw = [re.search(r"\|t2h" + str(i) + r"=([^\s\|\n]+)", map_content) for i in range(1, 6)]
            t1_bans_raw = [re.search(r"\|t1b" + str(i) + r"=([^\s\|\n]+)", map_content) for i in range(1, 6)]
            t2_bans_raw = [re.search(r"\|t2b" + str(i) + r"=([^\s\|\n]+)", map_content) for i in range(1, 6)]

            t1_picks = [resolver.resolve(m.group(1)) for m in t1_picks_raw if m]
            t2_picks = [resolver.resolve(m.group(1)) for m in t2_picks_raw if m]
            t1_bans = [resolver.resolve(m.group(1)) for m in t1_bans_raw if m]
            t2_bans = [resolver.resolve(m.group(1)) for m in t2_bans_raw if m]

            blue_picks = t1_picks if t1side == "blue" else t2_picks
            red_picks = t2_picks if t1side == "blue" else t1_picks
            blue_bans = t1_bans if t1side == "blue" else t2_bans
            red_bans = t2_bans if t1side == "blue" else t1_bans

            is_complete = len(blue_picks) == 5 and len(red_picks) == 5

            match_rec = {
                "match_id": match_id,
                "series_id": series_id,
                "series_format": bestof,
                "tournament_id": cfg["tournament_id"],
                "tournament_name": cfg["tournament_name"],
                "season": cfg["season"],
                "stage": cfg["stage"],
                "game_number": game_num,
                "date": raw_date,
                "date_iso": date_iso,
                "patch_version": cfg["patch_version"],
                "duration_seconds": duration_sec,
                "duration_str": duration_str,
                "blue_team_name": blue_team,
                "red_team_name": red_team,
                "winner_team_name": winner_team,
                "winner_side": winner_side,
                "is_blue_win": is_blue_win,
                "blue_pick_1": blue_picks[0] if len(blue_picks) > 0 else "",
                "blue_pick_2": blue_picks[1] if len(blue_picks) > 1 else "",
                "blue_pick_3": blue_picks[2] if len(blue_picks) > 2 else "",
                "blue_pick_4": blue_picks[3] if len(blue_picks) > 3 else "",
                "blue_pick_5": blue_picks[4] if len(blue_picks) > 4 else "",
                "red_pick_1": red_picks[0] if len(red_picks) > 0 else "",
                "red_pick_2": red_picks[1] if len(red_picks) > 1 else "",
                "red_pick_3": red_picks[2] if len(red_picks) > 2 else "",
                "red_pick_4": red_picks[3] if len(red_picks) > 3 else "",
                "red_pick_5": red_picks[4] if len(red_picks) > 4 else "",
                "blue_picks": ";".join(blue_picks),
                "red_picks": ";".join(red_picks),
                "blue_bans": ";".join(blue_bans),
                "red_bans": ";".join(red_bans),
                "draft_complete": is_complete,
                "vod_url": vod_url,
                "source": "Liquipedia MediaWiki API",
                "source_url": f"https://liquipedia.net/mobilelegends/{cfg['page_title']}",
            }
            match_records.append(match_rec)

            # Generate drafts
            action_order = 1
            for b in blue_bans:
                draft_records.append({
                    "match_id": match_id, "action_order": action_order, "phase": 1 if action_order <= 6 else 2,
                    "action_type": "ban", "team_side": "blue", "team_name": blue_team,
                    "hero_name": b, "is_team_winner": 1 if winner_side == "blue" else 0,
                    "patch_version": cfg["patch_version"], "tournament_name": cfg["tournament_name"],
                })
                action_order += 1
            for b in red_bans:
                draft_records.append({
                    "match_id": match_id, "action_order": action_order, "phase": 1 if action_order <= 6 else 2,
                    "action_type": "ban", "team_side": "red", "team_name": red_team,
                    "hero_name": b, "is_team_winner": 1 if winner_side == "red" else 0,
                    "patch_version": cfg["patch_version"], "tournament_name": cfg["tournament_name"],
                })
                action_order += 1
            for p in blue_picks:
                draft_records.append({
                    "match_id": match_id, "action_order": action_order, "phase": 1 if action_order <= 12 else 2,
                    "action_type": "pick", "team_side": "blue", "team_name": blue_team,
                    "hero_name": p, "is_team_winner": 1 if winner_side == "blue" else 0,
                    "patch_version": cfg["patch_version"], "tournament_name": cfg["tournament_name"],
                })
                action_order += 1
            for p in red_picks:
                draft_records.append({
                    "match_id": match_id, "action_order": action_order, "phase": 1 if action_order <= 12 else 2,
                    "action_type": "pick", "team_side": "red", "team_name": red_team,
                    "hero_name": p, "is_team_winner": 1 if winner_side == "red" else 0,
                    "patch_version": cfg["patch_version"], "tournament_name": cfg["tournament_name"],
                })
                action_order += 1

    return match_records, draft_records


def main():
    print()
    print("=" * 70)
    print("TAHAP 4: LIQUIPEDIA MULTI-PATCH MATCH SCRAPER & PARSER")
    print("=" * 70)
    print()

    resolver = HeroResolver(PROCESSED_DIR / "hero_meta.csv")

    all_matches = []
    all_drafts = []

    for cfg in TOURNAMENTS_CONFIG:
        wikitext, chash = fetch_raw_wikitext(cfg["page_title"])
        if not wikitext:
            logger.warning("Skipping tournament due to fetch error: %s", cfg["tournament_name"])
            continue

        matches, drafts = extract_matches_from_wikitext(wikitext, cfg, resolver)
        all_matches.extend(matches)
        all_drafts.extend(drafts)
        logger.info("Successfully extracted %d matches from %s (%s)", len(matches), cfg["tournament_name"], cfg["patch_version"])

    df_matches = pd.DataFrame(all_matches)
    df_drafts = pd.DataFrame(all_drafts)

    out_matches = PROCESSED_DIR / "liquipedia_matches.csv"
    out_drafts = PROCESSED_DIR / "liquipedia_drafts.csv"

    df_matches.to_csv(out_matches, index=False, encoding="utf-8")
    df_drafts.to_csv(out_drafts, index=False, encoding="utf-8")

    logger.info("Saved Liquipedia matches: %s (%d matches)", out_matches, len(df_matches))
    logger.info("Saved Liquipedia drafts: %s (%d actions)", out_drafts, len(df_drafts))

    print()
    print("COLLECTED LIQUIPEDIA MATCHES SUMMARY:")
    print("-" * 70)
    print(df_matches.groupby(["tournament_name", "patch_version"]).size().to_string())
    print("-" * 70)
    print(f"Total Matches Collected : {len(df_matches)}")
    print(f"Complete 5v5 Drafts     : {df_matches['draft_complete'].sum()} / {len(df_matches)}")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
