"""MLBB Dynamic Dataset Processor
===============================
Transforms raw MLBB datasets into 5 consolidated CSV files:
1. matches.csv        - Match results, series context, draft compositions & outcome labels
2. drafts.csv         - Turn-by-turn pick/ban actions for sequence & composition modeling
3. hero_meta.csv      - Hero attributes, base stats, roles, counters, and synergies
4. patch_changes.csv  - Longitudinal balance changes (buffs/nerfs/revamps) for RAG context
5. meta_snapshots.csv - Meta tier snapshots across patches and data sources

Designed for:
- XGBoost Win/Draft Prediction
- Dynamic Meta-Aware RAG Coaching
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from bs4 import BeautifulSoup

# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = Path("mlbb_dynamic_dataset")
RAW_DIR = BASE_DIR / "raw"
PROCESSED_DIR = BASE_DIR / "processed"
METADATA_DIR = BASE_DIR / "metadata"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("MLBB-Processor")

# ============================================================
# HELPER LOADERS
# ============================================================
def load_json(path: Path) -> Optional[Any]:
    """Safely load JSON file if exists."""
    if not path.exists():
        logger.warning("File not found: %s", path)
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.error("Error reading JSON from %s: %s", path, exc)
        return None


def clean_text(text: Optional[str]) -> str:
    """Strip wiki markup, excessive newlines, and whitespaces."""
    if not text:
        return ""
    # Remove {{ai|...}} or {{TextID|...}} wiki templates
    cleaned = re.sub(r"\{\{[^}]+?\|([^}|]+)\}\}", r"\1", text)
    cleaned = re.sub(r"\{\{[^}]+\}\}", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


# ============================================================
# HERO DICTIONARY & MAPPER
# ============================================================
class HeroRegistry:
    """Maintains consistent hero names, IDs, base stats, and cross-source mapping."""

    def __init__(self, raw_dir: Path):
        self.raw_dir = raw_dir
        self.by_id: Dict[str, dict] = {}
        self.by_name: Dict[str, dict] = {}
        self._build_registry()

    def _normalize_name(self, name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9]", "", name).lower()

    def _build_registry(self):
        # 1. Load MLBB-API hero-meta-final.json
        api_meta = load_json(self.raw_dir / "mlbb_api" / "v1" / "hero-meta-final.json")
        if api_meta and "data" in api_meta:
            for item in api_meta["data"]:
                name = item.get("hero_name")
                hid = item.get("id")
                if not name or name == "None":
                    continue
                hero_entry = {
                    "hero_id": hid,
                    "hero_name": name,
                    "uid": item.get("uid"),
                    "class": item.get("class", ""),
                    "laning": item.get("laning", []),
                    "skills_count": len(item.get("skills", [])),
                }
                if hid:
                    self.by_id[hid] = hero_entry
                norm = self._normalize_name(name)
                self.by_name[norm] = hero_entry

        # 2. Load Build Analyser hero details (base stats, damages, roles)
        ba_dir = self.raw_dir / "build_analyser" / "data" / "heroes"
        if ba_dir.exists():
            for f in ba_dir.glob("*.json"):
                ba_data = load_json(f)
                if not ba_data:
                    continue
                name = ba_data.get("name")
                if not name:
                    continue
                norm = self._normalize_name(name)
                if norm not in self.by_name:
                    hid = f"ba_{ba_data.get('id', norm)}"
                    self.by_name[norm] = {
                        "hero_id": hid,
                        "hero_name": name,
                        "uid": ba_data.get("id"),
                        "class": (ba_data.get("roles") or [""])[0],
                        "laning": ba_data.get("lanes", []),
                        "skills_count": len(ba_data.get("skills", [])),
                    }
                    self.by_id[hid] = self.by_name[norm]

                entry = self.by_name[norm]
                entry["roles"] = ba_data.get("roles", [])
                entry["lanes"] = ba_data.get("lanes", [])
                entry["specialties"] = ba_data.get("specialties", [])
                entry["damage_type"] = ba_data.get("damageType", "")
                entry["resource_type"] = ba_data.get("resourceType", "")

                base_stats = ba_data.get("baseStats", {})
                entry["base_hp"] = base_stats.get("hp", {}).get("base")
                entry["hp_growth"] = base_stats.get("hp", {}).get("growth")
                entry["base_mana"] = base_stats.get("mana", {}).get("base")
                entry["mana_growth"] = base_stats.get("mana", {}).get("growth")
                entry["base_physical_attack"] = base_stats.get("physicalAttack", {}).get("base")
                entry["physical_attack_growth"] = base_stats.get("physicalAttack", {}).get("growth")
                entry["base_magic_power"] = base_stats.get("magicPower", {}).get("base")
                entry["base_physical_defense"] = base_stats.get("physicalDefense", {}).get("base")
                entry["base_magic_defense"] = base_stats.get("magicDefense", {}).get("base")
                entry["base_attack_speed"] = base_stats.get("attackSpeed", {}).get("base")
                entry["base_movement_speed"] = base_stats.get("movementSpeed", {}).get("base")

        logger.info("HeroRegistry initialized with %d heroes.", len(self.by_name))

    def get_by_id(self, hero_id: str) -> Optional[dict]:
        return self.by_id.get(hero_id)

    def get_by_name(self, name: str) -> Optional[dict]:
        norm = self._normalize_name(name)
        return self.by_name.get(norm)

    def resolve_name(self, hero_id_or_name: str) -> str:
        if hero_id_or_name in self.by_id:
            return self.by_id[hero_id_or_name]["hero_name"]
        entry = self.get_by_name(hero_id_or_name)
        if entry:
            return entry["hero_name"]
        return hero_id_or_name


# ============================================================
# 1. PROCESS MATCHES & DRAFTS
# ============================================================
def process_matches_and_drafts(
    raw_dir: Path,
    registry: HeroRegistry,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process matches and drafts into tabular datasets for XGBoost modeling."""
    logger.info("Processing matches and drafts...")

    # Load teams mapping
    teams_meta = load_json(raw_dir / "mlbb_api" / "esports" / "teams" / "teams.json")
    teams_map = {}
    if teams_meta and "data" in teams_meta:
        for t in teams_meta["data"]:
            teams_map[t["team_id"]] = t.get("name", t["team_id"]).title()

    # Load tournaments mapping
    tourn_meta = load_json(raw_dir / "mlbb_api" / "esports" / "tournaments" / "tournaments.json")
    tourn_map = {}
    if tourn_meta and "data" in tourn_meta:
        for tn in tourn_meta["data"]:
            tourn_map[tn["tournament_id"]] = tn.get("name", tn["tournament_id"])

    # Load series mapping
    series_meta = load_json(raw_dir / "mlbb_api" / "esports" / "matches" / "series.json")
    series_map = {}
    if series_meta and "data" in series_meta:
        for s in series_meta["data"]:
            series_map[s["series_id"]] = s

    # Load match records
    matches_file = raw_dir / "mlbb_api" / "esports" / "matches" / "m5_knockout_matches.json"
    matches_meta = load_json(matches_file)
    matches_data = matches_meta.get("data", []) if matches_meta else []

    match_rows = []
    draft_rows = []

    for m in matches_data:
        match_id = m.get("match_id")
        series_id = m.get("series_id")
        tournament_id = m.get("tournament_id")
        tournament_name = tourn_map.get(tournament_id, "M5 World Championship")
        stage = m.get("stage")
        game_num = m.get("game_number")
        date_str = m.get("date")
        date_iso = m.get("date_iso")
        patch = m.get("patch", "1.8.44")
        duration_sec = m.get("duration_seconds")
        duration_str = m.get("duration_str")

        blue_id = m.get("blue_side")
        red_id = m.get("red_side")
        blue_name = teams_map.get(blue_id, blue_id)
        red_name = teams_map.get(red_id, red_id)

        winner_id = m.get("winner_team_id")
        winner_name = teams_map.get(winner_id, winner_id)
        winner_side = "blue" if winner_id == blue_id else "red"
        is_blue_win = 1 if winner_side == "blue" else 0

        # Parse draft actions
        draft_actions = m.get("draft", [])
        blue_picks_ids, blue_picks_names = [], []
        red_picks_ids, red_picks_names = [], []
        blue_bans_ids, blue_bans_names = [], []
        red_bans_ids, red_bans_names = [], []

        for action_idx, act in enumerate(draft_actions, start=1):
            act_type = act.get("type")  # 'pick' or 'ban'
            phase = act.get("phase")
            team_id = act.get("team_id")
            hero_id = act.get("hero_id")
            hero_name = registry.resolve_name(hero_id)
            hero_entry = registry.get_by_id(hero_id) or registry.get_by_name(hero_name) or {}
            hero_role = hero_entry.get("class", "Unknown")

            team_side = "blue" if team_id == blue_id else "red"
            is_team_winner = 1 if team_id == winner_id else 0

            # Store in draft_rows
            draft_rows.append({
                "match_id": match_id,
                "action_order": action_idx,
                "phase": phase,
                "action_type": act_type,
                "team_side": team_side,
                "team_id": team_id,
                "team_name": teams_map.get(team_id, team_id),
                "hero_id": hero_id,
                "hero_name": hero_name,
                "hero_role": hero_role,
                "is_team_winner": is_team_winner,
                "patch_version": patch,
                "tournament_name": tournament_name,
            })

            # Separate picks and bans
            if act_type == "pick":
                if team_id == blue_id:
                    blue_picks_ids.append(hero_id)
                    blue_picks_names.append(hero_name)
                else:
                    red_picks_ids.append(hero_id)
                    red_picks_names.append(hero_name)
            elif act_type == "ban":
                if team_id == blue_id:
                    blue_bans_ids.append(hero_id)
                    blue_bans_names.append(hero_name)
                else:
                    red_bans_ids.append(hero_id)
                    red_bans_names.append(hero_name)

        # Build match record with explicit pick/ban slots
        series_info = series_map.get(series_id, {})
        match_row = {
            "match_id": match_id,
            "series_id": series_id,
            "series_format": series_info.get("format", "BO5"),
            "series_score": series_info.get("score", ""),
            "tournament_id": tournament_id,
            "tournament_name": tournament_name,
            "stage": stage,
            "game_number": game_num,
            "date": date_str,
            "date_iso": date_iso,
            "patch_version": patch,
            "duration_seconds": duration_sec,
            "duration_str": duration_str,
            "blue_team_id": blue_id,
            "blue_team_name": blue_name,
            "red_team_id": red_id,
            "red_team_name": red_name,
            "winner_team_id": winner_id,
            "winner_team_name": winner_name,
            "winner_side": winner_side,
            "is_blue_win": is_blue_win,
            # Blue picks 1-5
            "blue_pick_1": blue_picks_names[0] if len(blue_picks_names) > 0 else "",
            "blue_pick_2": blue_picks_names[1] if len(blue_picks_names) > 1 else "",
            "blue_pick_3": blue_picks_names[2] if len(blue_picks_names) > 2 else "",
            "blue_pick_4": blue_picks_names[3] if len(blue_picks_names) > 3 else "",
            "blue_pick_5": blue_picks_names[4] if len(blue_picks_names) > 4 else "",
            # Red picks 1-5
            "red_pick_1": red_picks_names[0] if len(red_picks_names) > 0 else "",
            "red_pick_2": red_picks_names[1] if len(red_picks_names) > 1 else "",
            "red_pick_3": red_picks_names[2] if len(red_picks_names) > 2 else "",
            "red_pick_4": red_picks_names[3] if len(red_picks_names) > 3 else "",
            "red_pick_5": red_picks_names[4] if len(red_picks_names) > 4 else "",
            # Delimited collections
            "blue_picks": ";".join(blue_picks_names),
            "red_picks": ";".join(red_picks_names),
            "blue_picks_ids": ";".join(blue_picks_ids),
            "red_picks_ids": ";".join(red_picks_ids),
            "blue_bans": ";".join(blue_bans_names),
            "red_bans": ";".join(red_bans_names),
            "blue_bans_ids": ";".join(blue_bans_ids),
            "red_bans_ids": ";".join(red_bans_ids),
            "draft_complete": len(blue_picks_names) == 5 and len(red_picks_names) == 5,
            "vod_url": m.get("vod_url", ""),
        }
        match_rows.append(match_row)

    df_matches = pd.DataFrame(match_rows)
    df_drafts = pd.DataFrame(draft_rows)

    logger.info("Built matches.csv: %d rows, %d columns.", len(df_matches), len(df_matches.columns))
    logger.info("Built drafts.csv: %d rows, %d columns.", len(df_drafts), len(df_drafts.columns))
    return df_matches, df_drafts


# ============================================================
# 2. PROCESS HERO META & COUNTERS / SYNERGIES
# ============================================================
def process_hero_meta(
    raw_dir: Path,
    registry: HeroRegistry,
) -> pd.DataFrame:
    """Build unified hero_meta.csv containing base stats, roles, counters, synergies & pro rates."""
    logger.info("Processing hero meta...")

    # Load pro analytics
    hero_priority = load_json(raw_dir / "mlbb_api" / "analytics" / "output" / "hero_priority.json")
    priority_map = {}
    if hero_priority and "data" in hero_priority:
        for p in hero_priority["data"]:
            hid = p.get("hero_id")
            stats = p.get("observed_stats", {})
            priority_map[hid] = {
                "pro_tier": p.get("static_meta", {}).get("tier", ""),
                "pro_pick_count": stats.get("pick_count", 0),
                "pro_ban_count": stats.get("ban_count", 0),
                "pro_contest_count": stats.get("contest_count", 0),
                "pro_pick_rate": round(stats.get("pick_rate", 0.0), 4),
                "pro_ban_rate": round(stats.get("ban_rate", 0.0), 4),
                "pro_contest_rate": round(stats.get("contest_rate", 0.0), 4),
                "pro_win_rate": round(stats.get("win_rate", 0.0), 4),
                "pro_category": stats.get("category", ""),
                "pro_sample_size": stats.get("sample_size", 0),
            }

    # Load observed matchups for counters
    matchups_data = load_json(raw_dir / "mlbb_api" / "analytics" / "output" / "observed_matchups.json")
    counters_map: Dict[str, List[str]] = {}
    if matchups_data and "data" in matchups_data:
        for m in matchups_data["data"]:
            ha_id = m.get("hero_a_id")
            hb_name = m.get("hero_b_name")
            ha_wr = m.get("hero_a_win_rate", 0.5)
            # If hero_b has high win rate against hero_a, hero_b counters hero_a
            if ha_wr < 0.45 and hb_name:
                counters_map.setdefault(ha_id, []).append(f"{hb_name} ({round((1-ha_wr)*100, 1)}%)")

    # Load observed pairs for synergies
    pairs_data = load_json(raw_dir / "mlbb_api" / "analytics" / "output" / "observed_pairs.json")
    synergies_map: Dict[str, List[str]] = {}
    if pairs_data and "data" in pairs_data:
        for p in pairs_data["data"]:
            ha_id = p.get("hero_a_id")
            hb_name = p.get("hero_b_name")
            wr = p.get("win_rate", 0.5)
            if wr >= 0.50 and hb_name:
                synergies_map.setdefault(ha_id, []).append(f"{hb_name} ({round(wr*100, 1)}%)")

    # Parse Advisor tier list from HTML for current meta tier
    meta_html_path = raw_dir / "meta_advisor" / "meta.html"
    advisor_tiers: Dict[str, str] = {}
    advisor_stats: Dict[str, dict] = {}
    if meta_html_path.exists():
        try:
            soup = BeautifulSoup(meta_html_path.read_text(encoding="utf-8"), "html.parser")
            for h2 in soup.find_all("h2"):
                tier_label = h2.get_text(strip=True)
                if tier_label in ["S", "A", "B", "C", "D"]:
                    row = h2.find_parent("div").find_parent("div")
                    second_div = [c for c in row.children if c.name and c != h2.find_parent("div")]
                    if second_div:
                        for img in second_div[0].find_all("img"):
                            hname = img.get("alt")
                            if hname:
                                advisor_tiers[registry._normalize_name(hname)] = tier_label

            # Extract top cards stats
            for h3 in soup.find_all("h3"):
                card = h3.find_parent("div", class_=lambda c: c and "rounded" in c)
                if card and ("Win" in card.get_text() or "Pick" in card.get_text()):
                    text = card.get_text(" ", strip=True)
                    m_win = re.search(r"Win\s*([0-9.]+)\s*%", text)
                    m_pick = re.search(r"Pick\s*([0-9.]+)\s*%", text)
                    m_ban = re.search(r"Ban\s*([0-9.]+)\s*%", text)
                    hname = h3.get_text(strip=True)
                    advisor_stats[registry._normalize_name(hname)] = {
                        "adv_win_rate": float(m_win.group(1)) / 100.0 if m_win else None,
                        "adv_pick_rate": float(m_pick.group(1)) / 100.0 if m_pick else None,
                        "adv_ban_rate": float(m_ban.group(1)) / 100.0 if m_ban else None,
                    }
        except Exception as exc:
            logger.warning("Error parsing meta.html for hero meta: %s", exc)

    rows = []
    for norm_name, hero in sorted(registry.by_name.items(), key=lambda x: x[1]["hero_name"]):
        hid = hero.get("hero_id", "")
        hname = hero.get("hero_name", "")
        roles = hero.get("roles", [hero.get("class", "")])
        primary_role = roles[0] if len(roles) > 0 and roles[0] else hero.get("class", "Unknown")
        secondary_role = roles[1] if len(roles) > 1 else ""

        lanes = hero.get("lanes", hero.get("laning", []))
        primary_lane = lanes[0].title() if len(lanes) > 0 and lanes[0] else ""

        p_info = priority_map.get(hid, {})
        adv_tier = advisor_tiers.get(norm_name, p_info.get("pro_tier", "Unranked"))
        adv_stat = advisor_stats.get(norm_name, {})

        top_cntrs = "; ".join(counters_map.get(hid, [])[:4])
        top_syns = "; ".join(synergies_map.get(hid, [])[:4])

        rows.append({
            "hero_id": hid,
            "hero_name": hname,
            "role_primary": primary_role,
            "role_secondary": secondary_role,
            "lane_primary": primary_lane,
            "specialties": ", ".join(hero.get("specialties", [])),
            "damage_type": hero.get("damage_type", "unknown"),
            "resource_type": hero.get("resource_type", "mana"),
            "base_hp": hero.get("base_hp"),
            "hp_growth": hero.get("hp_growth"),
            "base_mana": hero.get("base_mana"),
            "mana_growth": hero.get("mana_growth"),
            "base_physical_attack": hero.get("base_physical_attack"),
            "physical_attack_growth": hero.get("physical_attack_growth"),
            "base_magic_power": hero.get("base_magic_power"),
            "base_physical_defense": hero.get("base_physical_defense"),
            "base_magic_defense": hero.get("base_magic_defense"),
            "base_attack_speed": hero.get("base_attack_speed"),
            "base_movement_speed": hero.get("base_movement_speed"),
            "skills_count": hero.get("skills_count", 4),
            "meta_tier_current": adv_tier,
            "pro_contest_rate": p_info.get("pro_contest_rate"),
            "pro_pick_rate": p_info.get("pro_pick_rate"),
            "pro_ban_rate": p_info.get("pro_ban_rate"),
            "pro_win_rate": p_info.get("pro_win_rate"),
            "pro_category": p_info.get("pro_category", ""),
            "pro_sample_size": p_info.get("pro_sample_size", 0),
            "advisor_win_rate": adv_stat.get("adv_win_rate"),
            "advisor_pick_rate": adv_stat.get("adv_pick_rate"),
            "advisor_ban_rate": adv_stat.get("adv_ban_rate"),
            "top_counters": top_cntrs,
            "top_synergies": top_syns,
        })

    df = pd.DataFrame(rows)
    logger.info("Built hero_meta.csv: %d rows, %d columns.", len(df), len(df.columns))
    return df


# ============================================================
# 3. PROCESS PATCH CHANGES
# ============================================================
def process_patch_changes(
    raw_dir: Path,
    registry: HeroRegistry,
) -> pd.DataFrame:
    """Build patch_changes.csv capturing buffs, nerfs, revamps, and adjustments for RAG."""
    logger.info("Processing patch changes...")

    patches_dir = raw_dir / "mlbb_api" / "patches"
    patches_catalog = load_json(patches_dir / "patches.json")

    patch_meta_lookup = {}
    if patches_catalog and "data" in patches_catalog:
        for p in patches_catalog["data"]:
            patch_meta_lookup[p.get("version")] = p

    changelogs_dir = patches_dir / "changelogs"
    rows = []

    if changelogs_dir.exists():
        for ch_file in sorted(changelogs_dir.glob("*.json")):
            ch_data = load_json(ch_file)
            if not ch_data:
                continue

            patch_id = ch_data.get("patch_id", ch_file.stem)
            version = ch_data.get("version", "")
            release_date = ch_data.get("release_date", "")
            meta = patch_meta_lookup.get(version, {})
            season = meta.get("season", "")

            # 1. Hero Adjustments
            for hero_adj in ch_data.get("hero_adjustments", []):
                hname = hero_adj.get("hero_name", "")
                hid = hero_adj.get("hero_id", "")
                if hid == "h_unknown" or not hid:
                    reg_entry = registry.get_by_name(hname)
                    if reg_entry:
                        hid = reg_entry["hero_id"]

                change_type = hero_adj.get("type", "adjustment").lower()
                summary = clean_text(hero_adj.get("summary", ""))
                details = clean_text(hero_adj.get("details", ""))

                rows.append({
                    "patch_id": patch_id,
                    "patch_version": version,
                    "release_date": release_date,
                    "season": season,
                    "target_type": "hero",
                    "target_id": hid,
                    "target_name": hname,
                    "change_type": change_type,
                    "summary": summary,
                    "details": details,
                })

            # 2. Equipment Adjustments
            for eq_adj in ch_data.get("equipment_adjustments", []):
                item_name = eq_adj.get("item_name", "")
                item_id = eq_adj.get("item_id", "")
                summary = clean_text(eq_adj.get("summary", ""))
                details = clean_text(eq_adj.get("details", ""))

                # Infer change type from summary/details
                text_lower = (summary + " " + details).lower()
                if "nerf" in text_lower or "reduced" in text_lower or "decreased" in text_lower:
                    ctype = "nerf"
                elif "buff" in text_lower or "increased" in text_lower or "enhanced" in text_lower:
                    ctype = "buff"
                elif "revamp" in text_lower or "redesign" in text_lower:
                    ctype = "revamp"
                else:
                    ctype = "adjustment"

                rows.append({
                    "patch_id": patch_id,
                    "patch_version": version,
                    "release_date": release_date,
                    "season": season,
                    "target_type": "equipment",
                    "target_id": item_id,
                    "target_name": item_name,
                    "change_type": ctype,
                    "summary": summary,
                    "details": details,
                })

    df = pd.DataFrame(rows)
    logger.info("Built patch_changes.csv: %d rows, %d columns.", len(df), len(df.columns))
    return df


# ============================================================
# 4. PROCESS META SNAPSHOTS
# ============================================================
def process_meta_snapshots(
    raw_dir: Path,
    registry: HeroRegistry,
) -> pd.DataFrame:
    """Build meta_snapshots.csv combining snapshots from API analytics, Meta Advisor & MLBB Lab."""
    logger.info("Processing meta snapshots...")
    rows = []

    # Source 1: MLBB-API Observed Pro Meta (Patch 1.8.44 M5)
    hero_priority = load_json(raw_dir / "mlbb_api" / "analytics" / "output" / "hero_priority.json")
    if hero_priority and "data" in hero_priority:
        patch_ver = hero_priority.get("patch", "1.8.44")
        for p in hero_priority["data"]:
            hid = p.get("hero_id")
            hname = p.get("hero_name")
            stats = p.get("observed_stats", {})
            static = p.get("static_meta", {})
            tier = static.get("tier", "B")
            cat = stats.get("category", "REGULAR")

            rows.append({
                "snapshot_id": f"api_{patch_ver}_{hid}",
                "source": "mlbb_api_pro_analytics",
                "patch_version": patch_ver,
                "snapshot_date": "2023-12-17",
                "hero_name": hname,
                "hero_id": hid,
                "role": static.get("class", ""),
                "lane": ", ".join(static.get("laning", [])),
                "tier_grade": tier,
                "win_rate": round(stats.get("win_rate", 0.0), 4),
                "pick_rate": round(stats.get("pick_rate", 0.0), 4),
                "ban_rate": round(stats.get("ban_rate", 0.0), 4),
                "contest_rate": round(stats.get("contest_rate", 0.0), 4),
                "sample_size": stats.get("sample_size", 0),
                "category": cat,
                "key_insights": f"{hname} had {round(stats.get('contest_rate',0)*100,1)}% contest rate in M5 World Championship.",
            })

    # Source 2: Meta Advisor (Patch 2.1.88 Tier List & Top Hero Cards)
    meta_html = raw_dir / "meta_advisor" / "meta.html"
    if meta_html.exists():
        try:
            soup = BeautifulSoup(meta_html.read_text(encoding="utf-8"), "html.parser")
            tier_desc = {
                "S": "God Tier. First pick or perma-ban.",
                "A": "Top Tier. Extremely strong in the current meta.",
                "B": "Solid Meta. Reliable picks with great utility.",
                "C": "Situational. Niche or counter picks.",
                "D": "Off-Meta. Underperforming in the current patch.",
            }

            # Hero cards with exact stats
            card_stats = {}
            for h3 in soup.find_all("h3"):
                card = h3.find_parent("div", class_=lambda c: c and "rounded" in c)
                if card and ("Win" in card.get_text() or "Pick" in card.get_text()):
                    text = card.get_text(" ", strip=True)
                    m_win = re.search(r"Win\s*([0-9.]+)\s*%", text)
                    m_pick = re.search(r"Pick\s*([0-9.]+)\s*%", text)
                    m_ban = re.search(r"Ban\s*([0-9.]+)\s*%", text)
                    hname = h3.get_text(strip=True)
                    card_stats[registry._normalize_name(hname)] = {
                        "win_rate": float(m_win.group(1)) / 100.0 if m_win else None,
                        "pick_rate": float(m_pick.group(1)) / 100.0 if m_pick else None,
                        "ban_rate": float(m_ban.group(1)) / 100.0 if m_ban else None,
                    }

            # S, A, B, C, D Tier lists
            for h2 in soup.find_all("h2"):
                tier_grade = h2.get_text(strip=True)
                if tier_grade in ["S", "A", "B", "C", "D"]:
                    row = h2.find_parent("div").find_parent("div")
                    second_div = [c for c in row.children if c.name and c != h2.find_parent("div")]
                    if second_div:
                        for img in second_div[0].find_all("img"):
                            hname = img.get("alt")
                            if not hname:
                                continue
                            norm = registry._normalize_name(hname)
                            reg_hero = registry.get_by_name(hname) or {}
                            hid = reg_hero.get("hero_id", f"meta_{norm}")
                            c_stat = card_stats.get(norm, {})

                            rows.append({
                                "snapshot_id": f"advisor_2.1.88_{norm}",
                                "source": "mlbb_meta_advisor",
                                "patch_version": "2.1.88",
                                "snapshot_date": "2026-08-20",
                                "hero_name": hname,
                                "hero_id": hid,
                                "role": reg_hero.get("class", ""),
                                "lane": ", ".join(reg_hero.get("laning", [])),
                                "tier_grade": tier_grade,
                                "win_rate": c_stat.get("win_rate"),
                                "pick_rate": c_stat.get("pick_rate"),
                                "ban_rate": c_stat.get("ban_rate"),
                                "contest_rate": (
                                    round(c_stat["pick_rate"] + c_stat["ban_rate"], 4)
                                    if c_stat.get("pick_rate") and c_stat.get("ban_rate")
                                    else None
                                ),
                                "sample_size": None,
                                "category": tier_desc.get(tier_grade, "Ranked Tier"),
                                "key_insights": f"Ranked in Tier {tier_grade} ({tier_desc.get(tier_grade, '')}) in Patch 2.1.88.",
                            })
        except Exception as exc:
            logger.warning("Error parsing meta.html for meta snapshots: %s", exc)

    # Source 3: MLBB Lab Meta Reports Overview
    lab_html = raw_dir / "mlbb_lab" / "reports.html"
    if lab_html.exists():
        try:
            soup = BeautifulSoup(lab_html.read_text(encoding="utf-8"), "html.parser")
            txt = soup.get_text(" ", strip=True)
            m_dataset = re.search(r"Current dataset:\s*([^·]+)·\s*([0-9]+)\s*recorded games\s*·\s*Updated\s*([0-9-]+)", txt)
            if m_dataset:
                tourn = m_dataset.group(1).strip()
                games = int(m_dataset.group(2))
                update_date = m_dataset.group(3).strip()
                rows.append({
                    "snapshot_id": f"lab_{update_date}_summary",
                    "source": "mlbb_lab_reports",
                    "patch_version": "2.1.95",
                    "snapshot_date": update_date,
                    "hero_name": "AGGREGATE_TOURNAMENT_REPORT",
                    "hero_id": "meta_lab_summary",
                    "role": "ALL",
                    "lane": "ALL",
                    "tier_grade": "PRO_DATASET",
                    "win_rate": None,
                    "pick_rate": None,
                    "ban_rate": None,
                    "contest_rate": None,
                    "sample_size": games,
                    "category": f"{tourn} Benchmark",
                    "key_insights": f"MLBB Lab recorded {games} competitive games for {tourn} as of {update_date}.",
                })
        except Exception as exc:
            logger.warning("Error parsing reports.html: %s", exc)

    df = pd.DataFrame(rows)
    logger.info("Built meta_snapshots.csv: %d rows, %d columns.", len(df), len(df.columns))
    return df


# ============================================================
# MAIN PIPELINE
# ============================================================
def main() -> None:
    print()
    print("=" * 70)
    print("MLBB DYNAMIC DATASET PROCESSOR (XGBOOST + RAG CONSOLIDATION)")
    print("=" * 70)
    print()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    registry = HeroRegistry(RAW_DIR)

    # 1. Matches & Drafts
    df_matches, df_drafts = process_matches_and_drafts(RAW_DIR, registry)
    matches_path = PROCESSED_DIR / "matches.csv"
    drafts_path = PROCESSED_DIR / "drafts.csv"
    df_matches.to_csv(matches_path, index=False, encoding="utf-8")
    df_drafts.to_csv(drafts_path, index=False, encoding="utf-8")

    # 2. Hero Meta
    df_hero_meta = process_hero_meta(RAW_DIR, registry)
    hero_meta_path = PROCESSED_DIR / "hero_meta.csv"
    df_hero_meta.to_csv(hero_meta_path, index=False, encoding="utf-8")

    # 3. Patch Changes
    df_patch_changes = process_patch_changes(RAW_DIR, registry)
    patch_changes_path = PROCESSED_DIR / "patch_changes.csv"
    df_patch_changes.to_csv(patch_changes_path, index=False, encoding="utf-8")

    # 4. Meta Snapshots
    df_meta_snapshots = process_meta_snapshots(RAW_DIR, registry)
    meta_snapshots_path = PROCESSED_DIR / "meta_snapshots.csv"
    df_meta_snapshots.to_csv(meta_snapshots_path, index=False, encoding="utf-8")

    # 5. Pipeline Summary Metadata
    summary_metadata = {
        "dataset_name": "MLBB Dynamic Meta Consolidated Dataset",
        "processed_timestamp": datetime.now(timezone.utc).isoformat(),
        "files": {
            "matches.csv": {
                "rows": len(df_matches),
                "columns": list(df_matches.columns),
                "target_column": "is_blue_win",
                "description": "Competitive matches with 5v5 draft compositions and outcome labels for XGBoost.",
            },
            "drafts.csv": {
                "rows": len(df_drafts),
                "columns": list(df_drafts.columns),
                "description": "Turn-by-turn pick and ban actions across competitive matches.",
            },
            "hero_meta.csv": {
                "rows": len(df_hero_meta),
                "columns": list(df_hero_meta.columns),
                "description": "Comprehensive hero attributes, base stats, growth rates, counters, and synergies.",
            },
            "patch_changes.csv": {
                "rows": len(df_patch_changes),
                "columns": list(df_patch_changes.columns),
                "description": "Granular patch notes adjustments (buffs/nerfs/revamps) for RAG context.",
            },
            "meta_snapshots.csv": {
                "rows": len(df_meta_snapshots),
                "columns": list(df_meta_snapshots.columns),
                "description": "Time-series & current patch meta tier lists and performance snapshots.",
            },
        },
    }

    metadata_file = METADATA_DIR / "processing_metadata.json"
    metadata_file.write_text(
        json.dumps(summary_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Saved processing metadata: %s", metadata_file)

    print()
    print("=" * 70)
    print("PROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"1. matches.csv        : {len(df_matches):>5} rows | {len(df_matches.columns):>2} cols -> {matches_path}")
    print(f"2. drafts.csv         : {len(df_drafts):>5} rows | {len(df_drafts.columns):>2} cols -> {drafts_path}")
    print(f"3. hero_meta.csv      : {len(df_hero_meta):>5} rows | {len(df_hero_meta.columns):>2} cols -> {hero_meta_path}")
    print(f"4. patch_changes.csv  : {len(df_patch_changes):>5} rows | {len(df_patch_changes.columns):>2} cols -> {patch_changes_path}")
    print(f"5. meta_snapshots.csv : {len(df_meta_snapshots):>5} rows | {len(df_meta_snapshots.columns):>2} cols -> {meta_snapshots_path}")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
