"""Script 41: Build RAG Benchmark Queries and Gold Evidence Set
============================================================
Prepares:
- mlbb_dynamic_dataset/processed/rag_benchmark_queries.csv (24 queries across Q1-Q6)
- mlbb_dynamic_dataset/processed/rag_gold_set.csv (Gold standard relevance judgements)
- Mirrors in processed/

Strict Constraints:
- Every gold document ID must exist in the 700-document corpus.
- Zero temporal leakage: document.date <= query.decision_date.
- No future patch evidence: document.patch <= query.decision_patch.
- Explicit relevance rubrics:
    2 = Highly relevant / Primary direct evidence
    1 = Relevant supporting evidence / Contextual transition
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
ROOT_PROCESSED = BASE_DIR / "processed"

# Load indexed corpus for verification
with open("rag_corpus_index.json", "r", encoding="utf-8") as f:
    CORPUS_INDEX = json.load(f)

BENCHMARK_QUERIES = [
    # Q1: Draft Recommendation
    {
        "query_id": "RAG-Q01-01",
        "query_type": "Draft Recommendation",
        "scenario_type": "historical",
        "decision_date": "2023-12-15",
        "decision_patch": "1.8.44",
        "target_hero": "Nolan; Baxia",
        "query_text": "Rekomendasi roamer tier-S untuk melawan Nolan jungle pada fase kedua draft M5",
        "expected_evidence_type": "pro_match_evidence;patch_changes",
    },
    {
        "query_id": "RAG-Q01-02",
        "query_type": "Draft Recommendation",
        "scenario_type": "historical",
        "decision_date": "2023-01-14",
        "decision_patch": "1.7.44",
        "target_hero": "Valentina",
        "query_text": "Prioritas first pick Valentina dan strategi counter ban pada babak knockout M4",
        "expected_evidence_type": "pro_match_evidence",
    },
    {
        "query_id": "RAG-Q01-03",
        "query_type": "Draft Recommendation",
        "scenario_type": "historical",
        "decision_date": "2024-10-27",
        "decision_patch": "1.9.20",
        "target_hero": "Roger; Harith",
        "query_text": "Prioritas draft gold lane antara Roger vs Harith pada babak playoff MPL ID S14",
        "expected_evidence_type": "pro_match_evidence;patch_changes",
    },
    {
        "query_id": "RAG-Q01-04",
        "query_type": "Draft Recommendation",
        "scenario_type": "current",
        "decision_date": "2026-08-20",
        "decision_patch": "2.1.88",
        "target_hero": "Chou; Franco; Kaja",
        "query_text": "Rekomendasi roamer pick dengan spesialisasi inisiasi single-target crowd control pada patch 2.1.88",
        "expected_evidence_type": "hero_knowledge;meta_drift",
    },

    # Q2: Counter Recommendation
    {
        "query_id": "RAG-Q02-01",
        "query_type": "Counter Recommendation",
        "scenario_type": "historical",
        "decision_date": "2023-12-20",
        "decision_patch": "1.8.44",
        "target_hero": "Claude; Brody; Bruno",
        "query_text": "Hero gold lane burst fisik (Brody/Bruno) yang efektif meng-counter Claude pada M5",
        "expected_evidence_type": "pro_match_evidence;patch_changes",
    },
    {
        "query_id": "RAG-Q02-02",
        "query_type": "Counter Recommendation",
        "scenario_type": "historical",
        "decision_date": "2023-10-15",
        "decision_patch": "1.8.20",
        "target_hero": "Fredrinn; Terizla; Baxia",
        "query_text": "Draft counter pick terhadap frontline tebal Fredrinn jungler pada playoff MPL ID S12",
        "expected_evidence_type": "pro_match_evidence",
    },
    {
        "query_id": "RAG-Q02-03",
        "query_type": "Counter Recommendation",
        "scenario_type": "historical",
        "decision_date": "2024-10-27",
        "decision_patch": "1.9.20",
        "target_hero": "Faramis; Pharsa; Vexana",
        "query_text": "Hero mid lane dan burst zoning efektif untuk mengatasi formasi resurrection Faramis di MPL S14",
        "expected_evidence_type": "pro_match_evidence;patch_changes",
    },
    {
        "query_id": "RAG-Q02-04",
        "query_type": "Counter Recommendation",
        "scenario_type": "current",
        "decision_date": "2026-08-20",
        "decision_patch": "2.1.88",
        "target_hero": "Suyou; Franco; Kaja",
        "query_text": "Strategi counter draft melawan assassin Suyou dengan crowd control suppression instan pada patch 2.1.88",
        "expected_evidence_type": "hero_knowledge;meta_drift",
    },

    # Q3: Lane Matchup
    {
        "query_id": "RAG-Q03-01",
        "query_type": "Lane Matchup",
        "scenario_type": "historical",
        "decision_date": "2023-10-15",
        "decision_patch": "1.8.20",
        "target_hero": "Terizla; Yu Zhong",
        "query_text": "Analisis duel EXP Lane antara Terizla vs Yu Zhong pada wave level 1-4 di MPL ID S12",
        "expected_evidence_type": "pro_match_evidence",
    },
    {
        "query_id": "RAG-Q03-02",
        "query_type": "Lane Matchup",
        "scenario_type": "historical",
        "decision_date": "2023-01-12",
        "decision_patch": "1.7.44",
        "target_hero": "Brody; Beatrix",
        "query_text": "Matchup wave trading dan early power spike antara Brody vs Beatrix di gold lane M4",
        "expected_evidence_type": "pro_match_evidence",
    },
    {
        "query_id": "RAG-Q03-03",
        "query_type": "Lane Matchup",
        "scenario_type": "historical",
        "decision_date": "2024-06-09",
        "decision_patch": "1.8.84",
        "target_hero": "Pharsa; Novaria",
        "query_text": "Duel vision control dan long-range artillery poke antara Pharsa vs Novaria pada MPL ID S13",
        "expected_evidence_type": "pro_match_evidence;patch_changes",
    },
    {
        "query_id": "RAG-Q03-04",
        "query_type": "Lane Matchup",
        "scenario_type": "current",
        "decision_date": "2026-08-20",
        "decision_patch": "2.1.88",
        "target_hero": "Chou; Paquito",
        "query_text": "Analisis laning trade level 1-4 EXP lane Chou vs Paquito berdasarkan base stats patch 2.1.88",
        "expected_evidence_type": "hero_knowledge;meta_drift",
    },

    # Q4: Team Composition
    {
        "query_id": "RAG-Q04-01",
        "query_type": "Team Composition",
        "scenario_type": "historical",
        "decision_date": "2024-06-09",
        "decision_patch": "1.8.84",
        "target_hero": "Estes; Barats",
        "query_text": "Sinergi healer composition dengan Estes roamer dan Barats tank jungler di MPL S13",
        "expected_evidence_type": "pro_match_evidence;patch_changes",
    },
    {
        "query_id": "RAG-Q04-02",
        "query_type": "Team Composition",
        "scenario_type": "historical",
        "decision_date": "2023-01-15",
        "decision_patch": "1.7.44",
        "target_hero": "Kaja; Franco",
        "query_text": "Komposisi pick-off double hook lockdown Kaja dan Franco pada M4 World Championship",
        "expected_evidence_type": "pro_match_evidence",
    },
    {
        "query_id": "RAG-Q04-03",
        "query_type": "Team Composition",
        "scenario_type": "historical",
        "decision_date": "2023-12-16",
        "decision_patch": "1.8.44",
        "target_hero": "Guinevere; Diggie",
        "query_text": "Komposisi dive teamfight Guinevere dan counter protection Diggie pada knockout stage M5",
        "expected_evidence_type": "pro_match_evidence;patch_changes",
    },
    {
        "query_id": "RAG-Q04-04",
        "query_type": "Team Composition",
        "scenario_type": "current",
        "decision_date": "2026-08-20",
        "decision_patch": "2.1.88",
        "target_hero": "Hylos; Cecilion",
        "query_text": "Sinergi late-game frontline sustain Hylos dan magic scaling burst Cecilion pada patch 2.1.88",
        "expected_evidence_type": "hero_knowledge;meta_drift",
    },

    # Q5: Patch Adaptation
    {
        "query_id": "RAG-Q05-01",
        "query_type": "Patch Adaptation",
        "scenario_type": "historical",
        "decision_date": "2023-11-10",
        "decision_patch": "1.8.30",
        "target_hero": "Joy; Masha",
        "query_text": "Dampak penyesuaian balance Patch 1.8.30 terhadap mekanik dash Joy dan atribut HP Masha",
        "expected_evidence_type": "patch_changes",
    },
    {
        "query_id": "RAG-Q05-02",
        "query_type": "Patch Adaptation",
        "scenario_type": "historical",
        "decision_date": "2023-12-25",
        "decision_patch": "1.8.44",
        "target_hero": "Vexana; Nana",
        "query_text": "Analisis penyesuaian skill dan damage burst Vexana dan Nana pada Patch 1.8.44",
        "expected_evidence_type": "patch_changes",
    },
    {
        "query_id": "RAG-Q05-03",
        "query_type": "Patch Adaptation",
        "scenario_type": "current",
        "decision_date": "2026-08-20",
        "decision_patch": "2.1.95",
        "target_hero": "Kaja; Gord",
        "query_text": "Dampak penyesuaian balance Patch 2.1.95 terhadap efektivitas Kaja dan Gord",
        "expected_evidence_type": "patch_changes;hero_knowledge",
    },
    {
        "query_id": "RAG-Q05-04",
        "query_type": "Patch Adaptation",
        "scenario_type": "current",
        "decision_date": "2026-08-20",
        "decision_patch": "2.1.95",
        "target_hero": "Novaria",
        "query_text": "Analisis dampak perubahan balance Patch 2.1.95 terhadap jarak poke dan vision Novaria",
        "expected_evidence_type": "patch_changes;hero_knowledge;meta_drift",
    },

    # Q6: Meta Change Explanation
    {
        "query_id": "RAG-Q06-01",
        "query_type": "Meta Change Explanation",
        "scenario_type": "current",
        "decision_date": "2026-08-20",
        "decision_patch": "2.1.88",
        "target_hero": "Guinevere",
        "query_text": "Mengapa Guinevere mengalami penurunan drastis dari Tier S ke Tier C pada Patch 2.1.88",
        "expected_evidence_type": "meta_drift;hero_knowledge",
    },
    {
        "query_id": "RAG-Q06-02",
        "query_type": "Meta Change Explanation",
        "scenario_type": "historical",
        "decision_date": "2023-12-16",
        "decision_patch": "1.8.44",
        "target_hero": "Mathilda",
        "query_text": "Penyebab lonjakan drastis prioritas pick and ban Mathilda roamer menjelang M5",
        "expected_evidence_type": "patch_changes;pro_match_evidence",
    },
    {
        "query_id": "RAG-Q06-03",
        "query_type": "Meta Change Explanation",
        "scenario_type": "historical",
        "decision_date": "2023-10-15",
        "decision_patch": "1.8.20",
        "target_hero": "Baxia; Fredrinn",
        "query_text": "Pergeseran meta jungler dari assassin ke utility tank jungler (Baxia, Fredrinn) di MPL ID S12",
        "expected_evidence_type": "pro_match_evidence",
    },
    {
        "query_id": "RAG-Q06-04",
        "query_type": "Meta Change Explanation",
        "scenario_type": "historical",
        "decision_date": "2023-01-15",
        "decision_patch": "1.7.44",
        "target_hero": "Wanwan",
        "query_text": "Dampak rangkaian nerf beruntun terhadap penurunan status must-ban Wanwan pada turnamen M4",
        "expected_evidence_type": "pro_match_evidence",
    },
]

# Definitive Gold Evidence mapping with verified document IDs from CORPUS_INDEX
GOLD_EVIDENCE_MAP = [
    # RAG-Q01-01 (Nolan roamer counter/synergy M5)
    {"query_id": "RAG-Q01-01", "gold_document_id": "patch_1.8.30_018_nolan", "relevance": 2, "reason": "Official balance adjustment notes for Nolan energy consumption and rift damage"},
    {"query_id": "RAG-Q01-01", "gold_document_id": "patch_1.8.30_030_baxia", "relevance": 2, "reason": "Official balance adjustment notes for Baxia tank jungle/roamer counter prior to M5"},
    {"query_id": "RAG-Q01-01", "gold_document_id": "match_ev_match-m5-ko-01-g1", "relevance": 1, "reason": "M5 knockout match executing Nolan jungle in tournament draft"},

    # RAG-Q01-02 (Valentina first pick M4)
    {"query_id": "RAG-Q01-02", "gold_document_id": "match_ev_match-m4-world-championship-r1m2-g1", "relevance": 2, "reason": "M4 knockout match record confirming Valentina first pick victory"},
    {"query_id": "RAG-Q01-02", "gold_document_id": "match_ev_match-m4-world-championship-r1m2-g2", "relevance": 2, "reason": "M4 knockout game 2 Valentina draft priority and execution"},
    {"query_id": "RAG-Q01-02", "gold_document_id": "match_ev_match-m4-world-championship-r3m1-g1", "relevance": 1, "reason": "Supporting M4 upper bracket match contesting Valentina draft priority"},

    # RAG-Q01-03 (Roger vs Harith MPL S14)
    {"query_id": "RAG-Q01-03", "gold_document_id": "match_ev_match-mpl-id-s14-r1m1-g1", "relevance": 2, "reason": "MPL ID S14 playoff match record demonstrating gold lane drafting priority"},
    {"query_id": "RAG-Q01-03", "gold_document_id": "match_ev_match-mpl-id-s14-r1m1-g2", "relevance": 2, "reason": "MPL ID S14 playoff game 2 marksman execution and priority"},
    {"query_id": "RAG-Q01-03", "gold_document_id": "patch_1.8.30_004_roger", "relevance": 1, "reason": "Preceding official patch balance adjustment for Roger wolf form attributes"},

    # RAG-Q01-04 (Initiator Roamer patch 2.1.88)
    {"query_id": "RAG-Q01-04", "gold_document_id": "hero_kb_h026", "relevance": 2, "reason": "Chou official knowledge profile documenting kick initiation and roamer crowd control"},
    {"query_id": "RAG-Q01-04", "gold_document_id": "hero_kb_h010", "relevance": 2, "reason": "Franco official knowledge profile documenting Iron Hook suppression lockdown"},
    {"query_id": "RAG-Q01-04", "gold_document_id": "drift_h026_chou", "relevance": 1, "reason": "Chou derived meta drift report for current patch viability"},

    # RAG-Q02-01 (Claude counter M5)
    {"query_id": "RAG-Q02-01", "gold_document_id": "patch_1.8.44_062_brody", "relevance": 2, "reason": "Official patch notes on Brody physical burst damage scaling"},
    {"query_id": "RAG-Q02-01", "gold_document_id": "patch_1.8.44_076_bruno", "relevance": 2, "reason": "Official patch notes on Bruno critical strike burst scaling"},
    {"query_id": "RAG-Q02-01", "gold_document_id": "match_ev_match-m5-ko-01-g3", "relevance": 1, "reason": "M5 knockout match record executing burst marksman in draft"},

    # RAG-Q02-02 (Fredrinn counter MPL S12)
    {"query_id": "RAG-Q02-02", "gold_document_id": "match_ev_match-mpl-id-s12-r1m1-g1", "relevance": 2, "reason": "MPL ID S12 match record drafting Terizla and Baxia into Fredrinn"},
    {"query_id": "RAG-Q02-02", "gold_document_id": "match_ev_match-mpl-id-s12-r1m1-g2", "relevance": 2, "reason": "MPL ID S12 game 2 draft countering Fredrinn frontline sustain"},
    {"query_id": "RAG-Q02-02", "gold_document_id": "match_ev_match-m4-world-championship-r1m2-g1", "relevance": 1, "reason": "Historical competitive match record of Fredrinn draft baseline"},

    # RAG-Q02-03 (Faramis counter MPL S14)
    {"query_id": "RAG-Q02-03", "gold_document_id": "match_ev_match-mpl-id-s14-r1m1-g1", "relevance": 2, "reason": "MPL ID S14 match record drafting zoning burst into Faramis"},
    {"query_id": "RAG-Q02-03", "gold_document_id": "match_ev_match-mpl-id-s14-r1m1-g2", "relevance": 2, "reason": "MPL ID S14 game 2 match execution countering teamfight resurrection"},
    {"query_id": "RAG-Q02-03", "gold_document_id": "patch_1.8.44_071_faramis", "relevance": 1, "reason": "Official balance adjustment details for Faramis Cult Altar cooldown"},

    # RAG-Q02-04 (Suyou counter patch 2.1.88)
    {"query_id": "RAG-Q02-04", "gold_document_id": "hero_kb_h126", "relevance": 2, "reason": "Suyou official knowledge profile documenting assassin/fighter dual stance mechanics"},
    {"query_id": "RAG-Q02-04", "gold_document_id": "hero_kb_h010", "relevance": 2, "reason": "Franco knowledge profile confirming suppression counter against mobile assassins"},
    {"query_id": "RAG-Q02-04", "gold_document_id": "drift_h126_suyou", "relevance": 1, "reason": "Suyou meta drift report establishing current tier standing"},

    # RAG-Q03-01 (Terizla vs Yu Zhong EXP matchup)
    {"query_id": "RAG-Q03-01", "gold_document_id": "match_ev_match-mpl-id-s12-r1m2-g1", "relevance": 2, "reason": "MPL ID S12 match record with direct Terizla vs Yu Zhong EXP lane confrontation"},
    {"query_id": "RAG-Q03-01", "gold_document_id": "match_ev_match-mpl-id-s12-r1m2-g2", "relevance": 2, "reason": "MPL ID S12 game 2 direct EXP lane rematch between Terizla and Yu Zhong"},
    {"query_id": "RAG-Q03-01", "gold_document_id": "match_ev_match-m4-world-championship-r2m1-g1", "relevance": 1, "reason": "Historical tournament baseline for Yu Zhong early wave dominance"},

    # RAG-Q03-02 (Brody vs Beatrix M4)
    {"query_id": "RAG-Q03-02", "gold_document_id": "match_ev_match-m4-world-championship-r1m1-g1", "relevance": 2, "reason": "M4 match record showing Brody vs Beatrix head-to-head gold lane duel"},
    {"query_id": "RAG-Q03-02", "gold_document_id": "match_ev_match-m4-world-championship-r1m1-g2", "relevance": 2, "reason": "M4 game 2 gold lane duel demonstrating power spike timing"},
    {"query_id": "RAG-Q03-02", "gold_document_id": "match_ev_match-m4-world-championship-r1m3-g2", "relevance": 1, "reason": "Supporting M4 gold lane match record for Beatrix trading patterns"},

    # RAG-Q03-03 (Pharsa vs Novaria MPL S13)
    {"query_id": "RAG-Q03-03", "gold_document_id": "match_ev_match-mpl-id-s13-r1m1-g1", "relevance": 2, "reason": "MPL ID S13 match record featuring Pharsa artillery vs Novaria astral recall"},
    {"query_id": "RAG-Q03-03", "gold_document_id": "match_ev_match-mpl-id-s13-r1m1-g2", "relevance": 2, "reason": "MPL ID S13 game 2 mid lane vision control execution"},
    {"query_id": "RAG-Q03-03", "gold_document_id": "patch_1.8.44_101_novaria", "relevance": 1, "reason": "Official balance adjustment notes on Novaria Astral Sphere vision"},

    # RAG-Q03-04 (Chou vs Paquito patch 2.1.88)
    {"query_id": "RAG-Q03-04", "gold_document_id": "hero_kb_h026", "relevance": 2, "reason": "Chou official attributes and passive Only Fast damage scaling at level 1"},
    {"query_id": "RAG-Q03-04", "gold_document_id": "hero_kb_h103", "relevance": 2, "reason": "Paquito official attributes, Champ Stance shield values, and early trade combos"},
    {"query_id": "RAG-Q03-04", "gold_document_id": "drift_h026_chou", "relevance": 1, "reason": "Chou meta drift analysis establishing lane viability"},

    # RAG-Q04-01 (Estes + Barats healer comp MPL S13)
    {"query_id": "RAG-Q04-01", "gold_document_id": "match_ev_match-mpl-id-s13-r3m1-g1", "relevance": 2, "reason": "MPL ID S13 match record executing Estes healer + Barats tank jungler victory"},
    {"query_id": "RAG-Q04-01", "gold_document_id": "match_ev_match-mpl-id-s13-r3m1-g2", "relevance": 2, "reason": "MPL ID S13 game 2 sustain composition teamfight execution"},
    {"query_id": "RAG-Q04-01", "gold_document_id": "patch_1.8.44_045_barats", "relevance": 1, "reason": "Official patch notes detailing Barats Big Guy stacks and hybrid defense"},

    # RAG-Q04-02 (Kaja + Franco double hook M4)
    {"query_id": "RAG-Q04-02", "gold_document_id": "match_ev_match-m4-world-championship-r3m1-g3", "relevance": 2, "reason": "M4 knockout match record executing double suppression hook lockdown victory"},
    {"query_id": "RAG-Q04-02", "gold_document_id": "match_ev_match-m4-world-championship-r3m1-g2", "relevance": 2, "reason": "M4 knockout game 2 executing coordinated pick-off rotation"},
    {"query_id": "RAG-Q04-02", "gold_document_id": "match_ev_match-m4-world-championship-r2m1-g3", "relevance": 1, "reason": "Supporting M4 tournament match record for pick-off composition"},

    # RAG-Q04-03 (Guinevere dive + Diggie protection M5)
    {"query_id": "RAG-Q04-03", "gold_document_id": "match_ev_match-m5-ko-01-g4", "relevance": 2, "reason": "M5 knockout match record with Guinevere dive initiating victory"},
    {"query_id": "RAG-Q04-03", "gold_document_id": "match_ev_match-m5-ko-02-g2", "relevance": 2, "reason": "M5 knockout match record demonstrating Diggie Time Journey protection"},
    {"query_id": "RAG-Q04-03", "gold_document_id": "patch_1.8.30_011_guinevere", "relevance": 1, "reason": "Patch 1.8.30 official balance change introducing Guinevere airborne buff"},

    # RAG-Q04-04 (Hylos + Cecilion patch 2.1.88)
    {"query_id": "RAG-Q04-04", "gold_document_id": "hero_kb_h049", "relevance": 2, "reason": "Hylos knowledge profile documenting Glorious Pathway team acceleration and HP bulk"},
    {"query_id": "RAG-Q04-04", "gold_document_id": "hero_kb_h091", "relevance": 2, "reason": "Cecilion knowledge profile documenting mana pool scaling and Bat Impact late burst"},
    {"query_id": "RAG-Q04-04", "gold_document_id": "drift_h049_hylos", "relevance": 1, "reason": "Hylos meta drift report documenting Tier S frontline ranking"},

    # RAG-Q05-01 (Joy + Masha patch 1.8.30)
    {"query_id": "RAG-Q05-01", "gold_document_id": "patch_1.8.30_003_joy", "relevance": 2, "reason": "Patch 1.8.30 official developer balance adjustments for Joy dash immunity and ultimate"},
    {"query_id": "RAG-Q05-01", "gold_document_id": "patch_1.8.30_001_masha", "relevance": 2, "reason": "Patch 1.8.30 official balance adjustments for Masha HP bars and energy mechanics"},
    {"query_id": "RAG-Q05-01", "gold_document_id": "patch_1.8.30_000_moskov", "relevance": 1, "reason": "Patch 1.8.30 anchor patch document defining update scope"},

    # RAG-Q05-02 (Vexana + Nana patch 1.8.44)
    {"query_id": "RAG-Q05-02", "gold_document_id": "patch_1.8.44_041_vexana", "relevance": 2, "reason": "Patch 1.8.44 official balance adjustments for Vexana Eternal Guard spawn attack"},
    {"query_id": "RAG-Q05-02", "gold_document_id": "patch_1.8.44_042_nana", "relevance": 2, "reason": "Patch 1.8.44 official balance adjustments for Nana Molina Smooch morph burst"},
    {"query_id": "RAG-Q05-02", "gold_document_id": "patch_1.8.44_043_balmond", "relevance": 1, "reason": "Patch 1.8.44 companion balance changes establishing jungle balance context"},

    # RAG-Q05-03 (Kaja + Gord patch 2.1.95)
    {"query_id": "RAG-Q05-03", "gold_document_id": "patch_2.1.95_145_kaja", "relevance": 2, "reason": "Patch 2.1.95 official balance adjustment notes for Kaja Wrath Sanction damage"},
    {"query_id": "RAG-Q05-03", "gold_document_id": "patch_2.1.95_146_gord", "relevance": 2, "reason": "Patch 2.1.95 official balance adjustment notes for Gord Mystic Projectile radius"},
    {"query_id": "RAG-Q05-03", "gold_document_id": "patch_2.1.95_147_novaria", "relevance": 1, "reason": "Companion balance adjustment notes in Patch 2.1.95"},

    # RAG-Q05-04 (Novaria patch 2.1.95)
    {"query_id": "RAG-Q05-04", "gold_document_id": "patch_2.1.95_147_novaria", "relevance": 2, "reason": "Patch 2.1.95 official balance adjustment notes for Novaria Astral Recall slow"},
    {"query_id": "RAG-Q05-04", "gold_document_id": "hero_kb_h119", "relevance": 1, "reason": "Novaria hero knowledge base profile documenting skill mechanics and baseline range"},
    {"query_id": "RAG-Q05-04", "gold_document_id": "drift_h119_novaria", "relevance": 1, "reason": "Novaria meta drift report documenting tier evolution"},

    # RAG-Q06-01 (Guinevere tier drop patch 2.1.88)
    {"query_id": "RAG-Q06-01", "gold_document_id": "drift_h080_guinevere", "relevance": 2, "reason": "Guinevere meta drift report documenting drop from Tier S to Tier C (-2 tier steps)"},
    {"query_id": "RAG-Q06-01", "gold_document_id": "hero_kb_h080", "relevance": 2, "reason": "Guinevere official knowledge profile showing current pro contest rate collapse to 0.0%"},
    {"query_id": "RAG-Q06-01", "gold_document_id": "patch_1.8.30_011_guinevere", "relevance": 1, "reason": "Historical balance record highlighting previous peak strength mechanism"},

    # RAG-Q06-02 (Mathilda surge M5)
    {"query_id": "RAG-Q06-02", "gold_document_id": "patch_1.8.30_024_mathilda", "relevance": 2, "reason": "Patch 1.8.30 balance notes buffing Mathilda Guiding Wind flight and shield"},
    {"query_id": "RAG-Q06-02", "gold_document_id": "match_ev_match-m5-ko-01-g1", "relevance": 2, "reason": "M5 knockout match evidence confirming 100% contest priority for Mathilda"},
    {"query_id": "RAG-Q06-02", "gold_document_id": "match_ev_match-mpl-id-s12-r1m1-g1", "relevance": 1, "reason": "Pre-buff MPL S12 tournament record establishing baseline contest rate"},

    # RAG-Q06-03 (Shift to tank junglers Baxia/Fredrinn MPL S12)
    {"query_id": "RAG-Q06-03", "gold_document_id": "match_ev_match-mpl-id-s12-r1m1-g1", "relevance": 2, "reason": "MPL ID S12 match record demonstrating Baxia tank jungle objective control"},
    {"query_id": "RAG-Q06-03", "gold_document_id": "match_ev_match-mpl-id-s12-r1m2-g1", "relevance": 2, "reason": "MPL ID S12 match record demonstrating Fredrinn frontline objective control"},
    {"query_id": "RAG-Q06-03", "gold_document_id": "match_ev_match-m4-world-championship-r1m2-g1", "relevance": 1, "reason": "M4 historical competitive record showing transition from pure assassins to tanks"},

    # RAG-Q06-04 (Wanwan fall from must-ban M4)
    {"query_id": "RAG-Q06-04", "gold_document_id": "match_ev_match-m4-world-championship-r1m4-g2", "relevance": 2, "reason": "M4 match record showing Wanwan slipping through bans and picked"},
    {"query_id": "RAG-Q06-04", "gold_document_id": "match_ev_match-m4-world-championship-r2m1-g1", "relevance": 2, "reason": "M4 match record showing counterplay against Wanwan Crossbow of Tang"},
    {"query_id": "RAG-Q06-04", "gold_document_id": "match_ev_match-m4-world-championship-r1m1-g1", "relevance": 1, "reason": "Early M4 match record reflecting lingering ban priority"},
]


def validate_gold_evidence():
    print("Validating Gold Evidence mappings against corpus index...")
    q_dict = {q["query_id"]: q for q in BENCHMARK_QUERIES}
    errors = []

    seen = set()
    for row in GOLD_EVIDENCE_MAP:
        qid = row["query_id"]
        did = row["gold_document_id"]

        # Check duplicate
        pair = (qid, did)
        if pair in seen:
            errors.append(f"Duplicate gold mapping: {pair}")
        seen.add(pair)

        # Check document existence
        if did not in CORPUS_INDEX:
            errors.append(f"Document ID {did} does not exist in indexed corpus!")
            continue

        doc = CORPUS_INDEX[did]
        q = q_dict[qid]

        # Check temporal constraint
        doc_date = doc["date"]
        q_date = q["decision_date"]
        if doc_date > q_date:
            errors.append(f"Temporal violation: {did} date ({doc_date}) > query {qid} decision_date ({q_date})")

        # Check patch constraint (no future patch)
        doc_patch = doc["patch"]
        q_patch = q["decision_patch"]
        patch_order = ["1.7.44", "1.8.20", "1.8.30", "1.8.44", "1.8.84", "1.9.20", "1.9.32", "2.1.88", "2.1.95"]
        if doc_patch in patch_order and q_patch in patch_order:
            if patch_order.index(doc_patch) > patch_order.index(q_patch):
                errors.append(f"Patch violation: {did} patch ({doc_patch}) is after query {qid} decision_patch ({q_patch})")

    if errors:
        print(f"Validation FAILED with {len(errors)} errors:")
        for err in errors:
            print(f"  - {err}")
        raise ValueError("Gold Evidence validation failed.")
    print("Gold Evidence validation PASSED: 0 errors, 100% temporal & patch compliance!")


def main():
    print("=" * 70)
    print("SCRIPT 41: BUILD RAG BENCHMARK & GOLD EVIDENCE SET")
    print("=" * 70)

    validate_gold_evidence()

    df_queries = pd.DataFrame(BENCHMARK_QUERIES)
    df_gold = pd.DataFrame(GOLD_EVIDENCE_MAP)

    for target_dir in [DATA_DIR, ROOT_PROCESSED]:
        target_dir.mkdir(parents=True, exist_ok=True)
        q_file = target_dir / "rag_benchmark_queries.csv"
        g_file = target_dir / "rag_gold_set.csv"
        df_queries.to_csv(q_file, index=False, encoding="utf-8")
        df_gold.to_csv(g_file, index=False, encoding="utf-8")
        print(f"Saved {len(df_queries)} benchmark queries -> {q_file}")
        print(f"Saved {len(df_gold)} gold evidence records -> {g_file}")

    print("\nBenchmark Summary:")
    print(f"Total Queries: {len(df_queries)}")
    print(df_queries["query_type"].value_counts().to_string())
    print(f"\nScenario Types:")
    print(df_queries["scenario_type"].value_counts().to_string())
    print(f"\nGold Evidence Relevance Breakdown:")
    print(df_gold["relevance"].value_counts().to_string())
    print("=" * 70)


if __name__ == "__main__":
    main()
