"""Tahap 9: RAG Document Corpus Preparation
===========================================
Menyusun korpus dokumen terstruktur berformat JSON untuk ingestasi RAG di masa depan.

PENTING:
- TIDAK membuat embeddings (no sentence-transformers/vector DB).
- TIDAK memanggil LLM.
- HANYA menyusun teks berbobot informasi tinggi dengan skema metadata formal:
  {
    "source": "...",
    "patch": "...",
    "date": "...",
    "hero": "...",
    "source_type": "...",
    "document_type": "..."
  }

Outputs:
- mlbb_dynamic_dataset/rag_documents/
  ├── hero_knowledge/
  ├── patch_changes/
  ├── meta_snapshots/
  ├── meta_drift/
  ├── pro_match_evidence/
  └── draft_patterns/
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import pandas as pd

# ============================================================
# PATHS & LOGGING
# ============================================================
BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
RAG_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "rag_documents"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("RAGDocBuilder")


def build_hero_knowledge_docs(df_hero: pd.DataFrame) -> int:
    target_dir = RAG_DIR / "hero_knowledge"
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for _, row in df_hero.iterrows():
        hero = row["hero_name"]
        hid = row["hero_id"]
        role = row["role_primary"]
        lane = row["lane_primary"]
        tier = row["meta_tier_current"]

        content = (
            f"Hero: {hero} (ID: {hid})\n"
            f"Primary Role: {role} | Secondary: {row['role_secondary'] if pd.notnull(row['role_secondary']) else 'None'}\n"
            f"Recommended Lane: {lane}\n"
            f"Damage Type: {row['damage_type']} | Resource: {row['resource_type']}\n"
            f"Specialties: {row['specialties']}\n"
            f"Base Attributes (Lvl 1): HP={row['base_hp']} (+{row['hp_growth']}/lvl), "
            f"Phys Atk={row['base_physical_attack']} (+{row['physical_attack_growth']}/lvl), "
            f"Phys Def={row['base_physical_defense']}, Magic Def={row['base_magic_defense']}, "
            f"Move Speed={row['base_movement_speed']}\n"
            f"Current Meta Tier: Tier {tier}\n"
            f"Pro Tournament Stats: Win Rate={row['pro_win_rate']}, Contest Rate={row['pro_contest_rate']}, "
            f"Category={row['pro_category']}\n"
            f"Key Counters: {row['top_counters'] if pd.notnull(row['top_counters']) else 'No hard counters recorded'}\n"
            f"Key Synergies: {row['top_synergies'] if pd.notnull(row['top_synergies']) else 'No established synergies recorded'}\n"
        )

        doc = {
            "metadata": {
                "source": "hero_meta.csv",
                "patch": "2.1.88",
                "date": "2026-08-20",
                "hero": hero,
                "source_type": "structured_feature_store",
                "document_type": "hero_knowledge",
                "role": role,
                "tier": tier,
            },
            "document_id": f"hero_kb_{hid}",
            "title": f"Hero Knowledge Profile: {hero}",
            "text": content,
        }

        fname = target_dir / f"hero_{hid}_{hero.lower().replace(' ', '_')}.json"
        fname.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        count += 1

    return count


def build_patch_change_docs(df_patches: pd.DataFrame) -> int:
    target_dir = RAG_DIR / "patch_changes"
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for idx, row in df_patches.iterrows():
        target_name = row["target_name"]
        target_type = row["target_type"]
        ctype = str(row["change_type"]).upper()
        patch_ver = row["patch_version"]
        rel_date = row["release_date"]
        summary = row["summary"]
        details = row["details"]

        content = (
            f"Patch {patch_ver} Balance Adjustment for {target_type.upper()}: {target_name}\n"
            f"Release Date: {rel_date} | Season: {row['season']}\n"
            f"Adjustment Type: {ctype}\n"
            f"Developer Rationale / Summary: {summary}\n"
            f"Stat & Skill Detail Changes: {details if pd.notnull(details) else 'None'}\n"
        )

        doc = {
            "metadata": {
                "source": f"mlbb_api/patches/{patch_ver}",
                "patch": patch_ver,
                "date": str(rel_date),
                "hero": target_name if target_type == "hero" else "EQUIPMENT",
                "source_type": "official_patch_notes",
                "document_type": "patch_changes",
                "change_type": ctype,
            },
            "document_id": f"patch_{patch_ver}_{idx:03d}_{target_name.lower().replace(' ', '_')}",
            "title": f"Patch {patch_ver} - {target_name} ({ctype})",
            "text": content,
        }

        fname = target_dir / f"patch_{patch_ver}_{idx:03d}_{target_name.lower().replace(' ', '_')}.json"
        fname.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        count += 1

    return count


def build_meta_drift_docs(df_drift: pd.DataFrame) -> int:
    target_dir = RAG_DIR / "meta_drift"
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    # Top shifters individual documents
    for _, row in df_drift.iterrows():
        hero = row["hero"]
        hid = row["hero_id"]
        cat = row["shift_category"]

        content = (
            f"Meta Drift Report: {hero} (Role: {row['role']}, Lane: {row['lane']})\n"
            f"Chronological Transition: Patch {row['previous_patch']} -> Patch {row['current_patch']}\n"
            f"Tier Evolution: {row['tier_change']}\n"
            f"Contest Rate Shift: {row['delta_contest_rate']:+.2%} (Pick Shift: {row['delta_pick_rate']:+.2%}, Ban Shift: {row['delta_ban_rate']:+.2%})\n"
            f"Observed Win Rate Shift: {row['delta_win_rate']:+.2%}\n"
            f"Drift Magnitude Score: {row['drift_score']}/100 | Classification: {cat}\n"
            f"Coaching Implication: {hero} experienced a {cat.replace('_', ' ').title()}. "
            f"Priority in draft planning should be adjusted accordingly.\n"
        )

        doc = {
            "metadata": {
                "source": "meta_drift.csv",
                "patch": row["current_patch"],
                "date": "2026-08-20",
                "hero": hero,
                "source_type": "derived_drift_analytics",
                "document_type": "meta_drift",
                "shift_category": cat,
                "tier_step_delta": int(row["tier_step_delta"]),
            },
            "document_id": f"drift_{hid}_{hero.lower()}",
            "title": f"Meta Drift Analysis: {hero} ({row['tier_change']})",
            "text": content,
        }

        fname = target_dir / f"drift_{hid}_{hero.lower()}.json"
        fname.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        count += 1

    return count


def build_pro_match_evidence_docs(df_matches: pd.DataFrame) -> int:
    target_dir = RAG_DIR / "pro_match_evidence"
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for _, row in df_matches.iterrows():
        mid = row["match_id"]
        tourn = row["tournament_name"]
        w_side = row["winner_side"].upper()
        dur_str = row["duration_str"]

        content = (
            f"Competitive Tournament Match Evidence: {mid}\n"
            f"Tournament: {tourn} ({row['stage']}) | Format: {row['series_format']} (Game {row['game_number']})\n"
            f"Date: {row['date']} | Patch: {row['patch_version']}\n"
            f"Duration: {dur_str} ({row['duration_seconds']} seconds)\n"
            f"Blue Side Team: {row['blue_team_name']}\n"
            f"  - Blue Picks: {row['blue_picks'].replace(';', ', ')}\n"
            f"  - Blue Bans : {row['blue_bans'].replace(';', ', ')}\n"
            f"Red Side Team: {row['red_team_name']}\n"
            f"  - Red Picks : {row['red_picks'].replace(';', ', ')}\n"
            f"  - Red Bans  : {row['red_bans'].replace(';', ', ')}\n"
            f"Result: {w_side} Side Victory ({row['winner_team_name']} won)\n"
            f"Key Observation: {row['winner_team_name']} won on {w_side} side executing the draft [{row['blue_picks'] if w_side=='BLUE' else row['red_picks']}].\n"
        )

        doc = {
            "metadata": {
                "source": "matches.csv",
                "patch": row["patch_version"],
                "date": str(row["date_iso"])[:10] if pd.notnull(row["date_iso"]) else "2023-12-10",
                "hero": "MULTIPLE",
                "source_type": "esports_match_record",
                "document_type": "pro_match_evidence",
                "winner_side": w_side,
            },
            "document_id": f"match_ev_{mid}",
            "title": f"Match Evidence: {mid} ({w_side} Win)",
            "text": content,
        }

        fname = target_dir / f"match_{mid}.json"
        fname.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        count += 1

    return count


def main():
    print()
    print("=" * 70)
    print("TAHAP 9: RAG DOCUMENT CORPUS PREPARATION")
    print("=" * 70)
    print()

    df_hero = pd.read_csv(DATA_DIR / "hero_meta.csv")
    df_patches = pd.read_csv(DATA_DIR / "patch_changes.csv")
    df_drift = pd.read_csv(DATA_DIR / "meta_drift.csv")
    df_matches = pd.read_csv(DATA_DIR / "matches.csv")

    n_hero = build_hero_knowledge_docs(df_hero)
    n_patch = build_patch_change_docs(df_patches)
    n_drift = build_meta_drift_docs(df_drift)
    n_match = build_pro_match_evidence_docs(df_matches)

    total_docs = n_hero + n_patch + n_drift + n_match

    # Create root level mirror link/folder if requested as rag_documents/
    root_rag = BASE_DIR / "rag_documents"
    root_rag.mkdir(parents=True, exist_ok=True)
    index_manifest = {
        "manifest_name": "MLBB Dynamic RAG Document Corpus",
        "total_documents": total_docs,
        "categories": {
            "hero_knowledge": n_hero,
            "patch_changes": n_patch,
            "meta_drift": n_drift,
            "pro_match_evidence": n_match,
        },
        "target_storage_path": str(RAG_DIR.resolve()),
    }
    (root_rag / "corpus_manifest.json").write_text(json.dumps(index_manifest, indent=2), encoding="utf-8")

    logger.info("RAG Corpus successfully generated with %d documents.", total_docs)

    print()
    print("RAG CORPUS INVENTORY SUMMARY:")
    print("-" * 70)
    print(f"1. Hero Knowledge Documents   : {n_hero:>4} files -> {RAG_DIR / 'hero_knowledge'}")
    print(f"2. Patch Changes Documents     : {n_patch:>4} files -> {RAG_DIR / 'patch_changes'}")
    print(f"3. Meta Drift Documents        : {n_drift:>4} files -> {RAG_DIR / 'meta_drift'}")
    print(f"4. Pro Match Evidence Docs     : {n_match:>4} files -> {RAG_DIR / 'pro_match_evidence'}")
    print("-" * 70)
    print(f"TOTAL RAG DOCUMENTS GENERATED  : {total_docs:>4} structured JSON documents")
    print(f"Corpus Manifest               : {root_rag / 'corpus_manifest.json'}")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
