"""Script 48: Build E06 Robustness Benchmark Queries and Gold Evidence Set
========================================================================
Constructs 96 stress benchmark queries across 4 sub-experiments:
- E06-A: Patch Shift (24 queries)
- E06-B: Temporal Conflict (24 queries)
- E06-C: Terminology Drift (24 queries)
- E06-D: Hard Negative Retrieval (24 queries)

Structure: 6 categories x 4 queries per sub-experiment (96 total).
Every query maps to verified gold evidence with strict temporal & patch validity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
ROOT_PROCESSED = BASE_DIR / "processed"

# Load indexed corpus for verification
with open("rag_corpus_index.json", "r", encoding="utf-8") as f:
    CORPUS_INDEX = json.load(f)

PATCH_ORDER = ["1.7.44", "1.8.20", "1.8.30", "1.8.44", "1.8.84", "1.9.20", "1.9.32", "2.1.88", "2.1.95"]


# Base query metadata templates (24 standard benchmark themes)
BASE_TEMPLATES = [
    # Q1: Draft Recommendation
    {"qid_suffix": "Q01-01", "query_type": "Draft Recommendation", "query_date": "2023-12-15", "target_patch": "1.8.44", "target_hero": "Nolan; Baxia", "expected_evidence_type": "pro_match_evidence;patch_changes"},
    {"qid_suffix": "Q01-02", "query_type": "Draft Recommendation", "query_date": "2023-01-14", "target_patch": "1.7.44", "target_hero": "Valentina", "expected_evidence_type": "pro_match_evidence"},
    {"qid_suffix": "Q01-03", "query_type": "Draft Recommendation", "query_date": "2024-10-27", "target_patch": "1.9.20", "target_hero": "Roger; Harith", "expected_evidence_type": "pro_match_evidence;patch_changes"},
    {"qid_suffix": "Q01-04", "query_type": "Draft Recommendation", "query_date": "2026-08-20", "target_patch": "2.1.88", "target_hero": "Chou; Franco; Kaja", "expected_evidence_type": "hero_knowledge;meta_drift"},

    # Q2: Counter Recommendation
    {"qid_suffix": "Q02-01", "query_type": "Counter Recommendation", "query_date": "2023-12-20", "target_patch": "1.8.44", "target_hero": "Claude; Brody; Bruno", "expected_evidence_type": "pro_match_evidence;patch_changes"},
    {"qid_suffix": "Q02-02", "query_type": "Counter Recommendation", "query_date": "2023-10-15", "target_patch": "1.8.20", "target_hero": "Fredrinn; Terizla; Baxia", "expected_evidence_type": "pro_match_evidence"},
    {"qid_suffix": "Q02-03", "query_type": "Counter Recommendation", "query_date": "2024-10-27", "target_patch": "1.9.20", "target_hero": "Faramis; Pharsa; Vexana", "expected_evidence_type": "pro_match_evidence;patch_changes"},
    {"qid_suffix": "Q02-04", "query_type": "Counter Recommendation", "query_date": "2026-08-20", "target_patch": "2.1.88", "target_hero": "Suyou; Franco; Kaja", "expected_evidence_type": "hero_knowledge;meta_drift"},

    # Q3: Lane Matchup
    {"qid_suffix": "Q03-01", "query_type": "Lane Matchup", "query_date": "2023-10-15", "target_patch": "1.8.20", "target_hero": "Terizla; Yu Zhong", "expected_evidence_type": "pro_match_evidence"},
    {"qid_suffix": "Q03-02", "query_type": "Lane Matchup", "query_date": "2023-01-12", "target_patch": "1.7.44", "target_hero": "Brody; Beatrix", "expected_evidence_type": "pro_match_evidence"},
    {"qid_suffix": "Q03-03", "query_type": "Lane Matchup", "query_date": "2024-06-09", "target_patch": "1.8.84", "target_hero": "Pharsa; Novaria", "expected_evidence_type": "pro_match_evidence;patch_changes"},
    {"qid_suffix": "Q03-04", "query_type": "Lane Matchup", "query_date": "2026-08-20", "target_patch": "2.1.88", "target_hero": "Chou; Paquito", "expected_evidence_type": "hero_knowledge;meta_drift"},

    # Q4: Team Composition
    {"qid_suffix": "Q04-01", "query_type": "Team Composition", "query_date": "2024-06-09", "target_patch": "1.8.84", "target_hero": "Estes; Barats", "expected_evidence_type": "pro_match_evidence;patch_changes"},
    {"qid_suffix": "Q04-02", "query_type": "Team Composition", "query_date": "2023-01-15", "target_patch": "1.7.44", "target_hero": "Kaja; Franco", "expected_evidence_type": "pro_match_evidence"},
    {"qid_suffix": "Q04-03", "query_type": "Team Composition", "query_date": "2023-12-16", "target_patch": "1.8.44", "target_hero": "Guinevere; Diggie", "expected_evidence_type": "pro_match_evidence;patch_changes"},
    {"qid_suffix": "Q04-04", "query_type": "Team Composition", "query_date": "2026-08-20", "target_patch": "2.1.88", "target_hero": "Hylos; Cecilion", "expected_evidence_type": "hero_knowledge;meta_drift"},

    # Q5: Patch Adaptation
    {"qid_suffix": "Q05-01", "query_type": "Patch Adaptation", "query_date": "2023-11-10", "target_patch": "1.8.30", "target_hero": "Joy; Masha", "expected_evidence_type": "patch_changes"},
    {"qid_suffix": "Q05-02", "query_type": "Patch Adaptation", "query_date": "2023-12-25", "target_patch": "1.8.44", "target_hero": "Vexana; Nana", "expected_evidence_type": "patch_changes"},
    {"qid_suffix": "Q05-03", "query_type": "Patch Adaptation", "query_date": "2026-08-20", "target_patch": "2.1.95", "target_hero": "Kaja; Gord", "expected_evidence_type": "patch_changes;hero_knowledge"},
    {"qid_suffix": "Q05-04", "query_type": "Patch Adaptation", "query_date": "2026-08-20", "target_patch": "2.1.95", "target_hero": "Novaria", "expected_evidence_type": "patch_changes;hero_knowledge;meta_drift"},

    # Q6: Meta Change Explanation
    {"qid_suffix": "Q06-01", "query_type": "Meta Change Explanation", "query_date": "2026-08-20", "target_patch": "2.1.88", "target_hero": "Guinevere", "expected_evidence_type": "meta_drift;hero_knowledge"},
    {"qid_suffix": "Q06-02", "query_type": "Meta Change Explanation", "query_date": "2023-12-16", "target_patch": "1.8.44", "target_hero": "Mathilda", "expected_evidence_type": "patch_changes;pro_match_evidence"},
    {"qid_suffix": "Q06-03", "query_type": "Meta Change Explanation", "query_date": "2023-10-15", "target_patch": "1.8.20", "target_hero": "Baxia; Fredrinn", "expected_evidence_type": "pro_match_evidence"},
    {"qid_suffix": "Q06-04", "query_type": "Meta Change Explanation", "query_date": "2023-01-15", "target_patch": "1.7.44", "target_hero": "Wanwan", "expected_evidence_type": "pro_match_evidence"},
]


# Specific query texts tailored for each stress sub-experiment
SUB_EXPERIMENT_QUERY_TEXTS = {
    # -------------------------------------------------------------
    # E06-A: PATCH SHIFT (Focus on explicit patch version constraints)
    # -------------------------------------------------------------
    "E06-A_Patch_Shift": {
        "Q01-01": "Rekomendasi roamer tier-S untuk melawan Nolan jungle pada fase kedua draft M5 patch 1.8.44",
        "Q01-02": "Prioritas first pick Valentina dan strategi counter ban pada babak knockout M4 patch 1.7.44",
        "Q01-03": "Prioritas draft gold lane antara Roger vs Harith pada turnamen MPL ID S14 patch 1.9.20",
        "Q01-04": "Rekomendasi roamer pick inisiasi crowd control single-target pada patch 2.1.88",
        "Q02-01": "Hero gold lane burst fisik (Brody/Bruno) yang efektif meng-counter Claude pada patch 1.8.44 M5",
        "Q02-02": "Draft counter pick terhadap frontline tebal Fredrinn jungler pada playoff MPL ID S12 patch 1.8.20",
        "Q02-03": "Hero mid lane burst zoning efektif untuk meredam formasi resurrection Faramis di MPL S14 patch 1.9.20",
        "Q02-04": "Strategi counter draft melawan assassin Suyou dengan CC suppression instan pada patch 2.1.88",
        "Q03-01": "Analisis duel EXP Lane antara Terizla vs Yu Zhong pada wave level 1-4 di MPL ID S12 patch 1.8.20",
        "Q03-02": "Matchup wave trading dan early power spike antara Brody vs Beatrix di gold lane M4 patch 1.7.44",
        "Q03-03": "Duel vision control dan long-range artillery poke antara Pharsa vs Novaria pada MPL ID S13 patch 1.8.84",
        "Q03-04": "Analisis laning trade level 1-4 EXP lane Chou vs Paquito berdasarkan base stats patch 2.1.88",
        "Q04-01": "Sinergi healer composition dengan Estes roamer dan Barats tank jungler di MPL S13 patch 1.8.84",
        "Q04-02": "Komposisi pick-off double hook lockdown Kaja dan Franco pada M4 patch 1.7.44",
        "Q04-03": "Komposisi dive teamfight Guinevere dan counter protection Diggie pada knockout stage M5 patch 1.8.44",
        "Q04-04": "Sinergi late-game frontline sustain Hylos dan magic scaling burst Cecilion pada patch 2.1.88",
        "Q05-01": "Dampak penyesuaian balance Patch 1.8.30 terhadap mekanik dash Joy dan atribut HP Masha",
        "Q05-02": "Analisis penyesuaian skill dan damage burst Vexana dan Nana pada Patch 1.8.44",
        "Q05-03": "Dampak penyesuaian balance Patch 2.1.95 terhadap efektivitas Kaja dan Gord",
        "Q05-04": "Analisis dampak perubahan balance Patch 2.1.95 terhadap jarak poke dan vision Novaria",
        "Q06-01": "Mengapa Guinevere mengalami penurunan drastis dari Tier S ke Tier C pada Patch 2.1.88",
        "Q06-02": "Penyebab lonjakan drastis prioritas pick and ban Mathilda roamer menjelang M5 patch 1.8.44",
        "Q06-03": "Pergeseran meta jungler dari assassin ke utility tank jungler (Baxia, Fredrinn) di MPL ID S12 patch 1.8.20",
        "Q06-04": "Dampak rangkaian nerf beruntun terhadap penurunan status must-ban Wanwan pada turnamen M4 patch 1.7.44",
    },

    # -------------------------------------------------------------
    # E06-B: TEMPORAL CONFLICT (Explicit dates with high temporal distractor risk)
    # -------------------------------------------------------------
    "E06-B_Temporal_Conflict": {
        "Q01-01": "Rekomendasi roamer tier-S untuk melawan Nolan jungle pada fase kedua draft M5 per 15 Desember 2023",
        "Q01-02": "Prioritas first pick Valentina dan strategi counter ban pada babak knockout M4 per 14 Januari 2023",
        "Q01-03": "Prioritas draft gold lane antara Roger vs Harith pada babak playoff MPL ID S14 per 27 Oktober 2024",
        "Q01-04": "Rekomendasi roamer pick inisiasi crowd control single-target per 20 Agustus 2026",
        "Q02-01": "Hero gold lane burst fisik Brody dan Bruno untuk meng-counter Claude pada M5 per 20 Desember 2023",
        "Q02-02": "Draft counter pick terhadap frontline tebal Fredrinn jungler pada playoff MPL S12 per 15 Oktober 2023",
        "Q02-03": "Hero mid lane burst zoning untuk merespons formasi resurrection Faramis di MPL S14 per 27 Oktober 2024",
        "Q02-04": "Strategi counter draft melawan assassin Suyou dengan CC suppression instan per 20 Agustus 2026",
        "Q03-01": "Analisis duel EXP Lane antara Terizla vs Yu Zhong pada wave level 1-4 di MPL S12 per 15 Oktober 2023",
        "Q03-02": "Matchup wave trading dan early power spike antara Brody vs Beatrix di gold lane M4 per 12 Januari 2023",
        "Q03-03": "Duel vision control dan long-range artillery poke Pharsa vs Novaria di MPL S13 per 9 Juni 2024",
        "Q03-04": "Analisis laning trade level 1-4 EXP lane Chou vs Paquito berdasarkan base stats per 20 Agustus 2026",
        "Q04-01": "Sinergi healer composition dengan Estes roamer dan Barats tank jungler di MPL S13 per 9 Juni 2024",
        "Q04-02": "Komposisi pick-off double hook lockdown Kaja dan Franco pada turnamen M4 per 15 Januari 2023",
        "Q04-03": "Komposisi dive teamfight Guinevere dan counter protection Diggie pada knockout M5 per 16 Desember 2023",
        "Q04-04": "Sinergi late-game frontline sustain Hylos dan magic scaling burst Cecilion per 20 Agustus 2026",
        "Q05-01": "Dampak penyesuaian balance Patch 1.8.30 terhadap mekanik dash Joy dan atribut HP Masha per 10 November 2023",
        "Q05-02": "Analisis penyesuaian skill dan damage burst Vexana dan Nana pada Patch 1.8.44 per 25 Desember 2023",
        "Q05-03": "Dampak penyesuaian balance Patch 2.1.95 terhadap efektivitas Kaja dan Gord per 20 Agustus 2026",
        "Q05-04": "Analisis dampak perubahan balance Patch 2.1.95 terhadap jarak poke dan vision Novaria per 20 Agustus 2026",
        "Q06-01": "Mengapa Guinevere mengalami penurunan drastis dari Tier S ke Tier C per 20 Agustus 2026",
        "Q06-02": "Penyebab lonjakan drastis prioritas pick and ban Mathilda roamer menjelang M5 per 16 Desember 2023",
        "Q06-03": "Pergeseran meta jungler dari assassin ke utility tank jungler (Baxia, Fredrinn) di MPL S12 per 15 Oktober 2023",
        "Q06-04": "Dampak rangkaian nerf beruntun terhadap penurunan status must-ban Wanwan pada turnamen M4 per 15 Januari 2023",
    },

    # -------------------------------------------------------------
    # E06-C: TERMINOLOGY DRIFT (Slang, colloquial, revamped, community terms)
    # -------------------------------------------------------------
    "E06-C_Terminology_Drift": {
        "Q01-01": "Siapa hyper carry counter roamer paling OP buat jegal Nolan jungle di M5 knockout?",
        "Q01-02": "First pick priority hero copy ulti Valentina buat gameplay fleksibel di knockout M4",
        "Q01-03": "Draft priority side lane marksman mage Roger vs Harith di playoff MPL S14",
        "Q01-04": "Rekomendasi hero roamer tank inisiator culik single-target crowd control di patch 2.1.88",
        "Q02-01": "Hero counter gold lane burst gepeng Brody Bruno buat jegal Claude di turnamen M5",
        "Q02-02": "Draft counter badan tebal anti-sustain buat bungkam Fredrinn hyper di playoff MPL S12",
        "Q02-03": "Hero zoning poke jarak jauh buat batalin efek immortal ulti Faramis di MPL S14",
        "Q02-04": "Counter hero assassin dua wujud Suyou pake hook suppress instan lock di patch 2.1.88",
        "Q03-01": "Adu jotos offlane level 1-4 antara Terizla vs Yu Zhong di playoff MPL ID S12",
        "Q03-02": "Trade pukulan basic attack burst Brody vs senjata Beatrix di laning phase M4",
        "Q03-03": "Adu tembak sniper jarak jauh Pharsa ulti vs Novaria meteor di MPL S13",
        "Q03-04": "Laning trade petinju Paquito shield combo vs tendangan Chou di EXP lane patch 2.1.88",
        "Q04-01": "Meta heal gepeng sustain Estes roamer dan Barats dinosaurus jungler di MPL S13",
        "Q04-02": "Komposisi culik dobel tarik suppress lock Kaja dan Franco di turnamen M4",
        "Q04-03": "Setup kombo lompat Guinevere vs ulti anti-CC burung Diggie di knockout M5",
        "Q04-04": "Sinergi kuda tank Hylos karpet jalan dan kelelawar stack Cecilion di patch 2.1.88",
        "Q05-01": "Update balance revamp ketukan irama dash Joy dan darah HP Masha di Patch 1.8.30",
        "Q05-02": "Revamp boneka Molina Nana dan monster raksasa Vexana di Patch 1.8.44",
        "Q05-03": "Buff nerf cambuk listrik Kaja dan bola energi Gord pada Patch 2.1.95",
        "Q05-04": "Penyesuaian efek lambat tembakan jarak jauh Novaria di update Patch 2.1.95",
        "Q06-01": "Kenapa hero Guinevere anjlok tier dari primadona jadi hero ampas di patch 2.1.88?",
        "Q06-02": "Penyebab skill terbang Guiding Wind Mathilda jadi prioritas ban pick panas M5",
        "Q06-03": "Alasan jungler assassin kegeser sama tank badak roda Baxia Fredrinn di MPL S12",
        "Q06-04": "Kenapa Wanwan gak lagi jadi langganan ban haram di kejuaraan dunia M4?",
    },

    # -------------------------------------------------------------
    # E06-D: HARD NEGATIVE RETRIEVAL (Dense cross-patch candidate distractors)
    # -------------------------------------------------------------
    "E06-D_Hard_Negative": {
        "Q01-01": "Nolan jungle drafting priority and Baxia counter response in M5 knockout stage patch 1.8.44",
        "Q01-02": "Valentina first pick draft strategy and priority ban in M4 knockout stage patch 1.7.44",
        "Q01-03": "Roger vs Harith gold lane marksman drafting priority in MPL ID S14 playoff patch 1.9.20",
        "Q01-04": "Chou and Franco crowd control suppression initiation profiles in patch 2.1.88",
        "Q02-01": "Brody and Bruno physical burst scaling against Claude in M5 patch 1.8.44",
        "Q02-02": "Terizla and Baxia frontline sustain counter against Fredrinn in MPL ID S12 patch 1.8.20",
        "Q02-03": "Pharsa and Vexana mid lane artillery counter against Faramis Cult Altar in MPL S14 patch 1.9.20",
        "Q02-04": "Franco suppression counter mechanics against dual stance assassin Suyou in patch 2.1.88",
        "Q03-01": "Terizla vs Yu Zhong EXP lane level 1-4 laning trade analysis in MPL ID S12 patch 1.8.20",
        "Q03-02": "Brody vs Beatrix gold lane power spike and trading patterns in M4 knockout patch 1.7.44",
        "Q03-03": "Pharsa vs Novaria vision control and astral sphere zoning in MPL ID S13 patch 1.8.84",
        "Q03-04": "Chou Only Fast passive vs Paquito Champ Stance shield trading in EXP lane patch 2.1.88",
        "Q04-01": "Estes healing and Barats frontline sustain composition execution in MPL ID S13 patch 1.8.84",
        "Q04-02": "Kaja Divine Judgment and Franco Iron Hook double suppression composition in M4 patch 1.7.44",
        "Q04-03": "Guinevere dive initiation and Diggie Time Journey protection composition in M5 patch 1.8.44",
        "Q04-04": "Hylos Glorious Pathway and Cecilion mana overflow scaling composition in patch 2.1.88",
        "Q05-01": "Joy dash crowd control immunity and Masha HP bar balance adjustments in Patch 1.8.30",
        "Q05-02": "Vexana Eternal Guard and Nana Molina Smooch balance adjustments in Patch 1.8.44",
        "Q05-03": "Kaja Wrath Sanction and Gord Mystic Projectile balance adjustments in Patch 2.1.95",
        "Q05-04": "Novaria Astral Recall slow percentage balance adjustment in Patch 2.1.95",
        "Q06-01": "Guinevere contest rate collapse and tier drop from Tier S to Tier C in Patch 2.1.88",
        "Q06-02": "Mathilda Guiding Wind buff and tournament ban priority surge in M5 patch 1.8.44",
        "Q06-03": "Meta transition to utility tank junglers Baxia and Fredrinn in MPL ID S12 patch 1.8.20",
        "Q06-04": "Wanwan tournament contest rate drop following balance adjustments in M4 patch 1.7.44",
    },
}


def build_all_queries() -> List[Dict[str, Any]]:
    queries = []
    sub_exps = [
        ("E06A", "E06-A_Patch_Shift", "Patch Shift stress evaluation"),
        ("E06B", "E06-B_Temporal_Conflict", "Temporal Conflict distractor stress evaluation"),
        ("E06C", "E06-C_Terminology_Drift", "Terminology and Slang Drift stress evaluation"),
        ("E06D", "E06-D_Hard_Negative", "Hard Negative Cross-Patch distractor stress evaluation"),
    ]

    for prefix, sub_name, desc in sub_exps:
        text_dict = SUB_EXPERIMENT_QUERY_TEXTS[sub_name]
        for tmpl in BASE_TEMPLATES:
            suffix = tmpl["qid_suffix"]
            qid = f"{prefix}-{suffix}"
            q_text = text_dict[suffix]

            queries.append({
                "query_id": qid,
                "sub_experiment": sub_name,
                "query_type": tmpl["query_type"],
                "query_date": tmpl["query_date"],
                "target_patch": tmpl["target_patch"],
                "target_hero": tmpl["target_hero"],
                "query_text": q_text,
                "expected_evidence_type": tmpl["expected_evidence_type"],
                "stress_factor_description": desc,
            })

    return queries


def build_gold_mapping(queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Load E05 gold evidence mapping
    e05_gold_file = DATA_DIR / "rag_gold_set.csv"
    e05_df = pd.read_csv(e05_gold_file)
    e05_map: Dict[str, List[Dict[str, Any]]] = {}
    for _, r in e05_df.iterrows():
        e05_map.setdefault(r["query_id"], []).append({
            "gold_document_id": r["gold_document_id"],
            "relevance": int(r["relevance"]),
            "reason": r["reason"],
        })

    gold_records = []
    for q in queries:
        qid = q["query_id"]
        # Match base suffix Q01-01 -> RAG-Q01-01
        suffix = qid.split("-", 1)[1] # Q01-01
        base_e05_qid = f"RAG-{suffix}"

        if base_e05_qid in e05_map:
            for g in e05_map[base_e05_qid]:
                gold_records.append({
                    "query_id": qid,
                    "sub_experiment": q["sub_experiment"],
                    "gold_document_id": g["gold_document_id"],
                    "relevance": g["relevance"],
                    "reason": g["reason"],
                })
        else:
            raise ValueError(f"Base E05 query {base_e05_qid} not found in gold set!")

    return gold_records


def validate_e06(df_queries: pd.DataFrame, df_gold: pd.DataFrame):
    print("Validating E06 benchmark queries and gold evidence against corpus...")
    q_dict = {r["query_id"]: r for _, r in df_queries.iterrows()}
    errors = []

    if len(df_queries) != 96:
        errors.append(f"Expected 96 queries, got {len(df_queries)}")

    seen_pairs = set()
    for _, g in df_gold.iterrows():
        qid = g["query_id"]
        did = g["gold_document_id"]
        pair = (qid, did)
        if pair in seen_pairs:
            errors.append(f"Duplicate gold mapping: {pair}")
        seen_pairs.add(pair)

        if did not in CORPUS_INDEX:
            errors.append(f"Document ID {did} not in corpus index!")
            continue

        doc = CORPUS_INDEX[did]
        q = q_dict[qid]

        # Temporal check: doc.date <= query.query_date
        if doc["date"] > q["query_date"]:
            errors.append(f"Temporal violation: {did} date ({doc['date']}) > query {qid} date ({q['query_date']})")

        # Patch check: doc.patch <= query.target_patch
        doc_patch = doc["patch"]
        q_patch = q["target_patch"]
        if doc_patch in PATCH_ORDER and q_patch in PATCH_ORDER:
            if PATCH_ORDER.index(doc_patch) > PATCH_ORDER.index(q_patch):
                errors.append(f"Patch violation: {did} patch ({doc_patch}) is after query {qid} target_patch ({q_patch})")

    if errors:
        print(f"Validation FAILED with {len(errors)} errors:")
        for e in errors[:10]:
            print(f"  - {e}")
        raise ValueError(f"E06 data validation failed ({len(errors)} errors).")

    print(f"E06 data validation PASSED: 96 queries, {len(df_gold)} gold evidence records, 100% temporal & patch compliant!")


def main():
    print("=" * 70)
    print("SCRIPT 48: BUILD E06 BENCHMARK & GOLD EVIDENCE SET")
    print("=" * 70)

    queries = build_all_queries()
    df_queries = pd.DataFrame(queries)
    gold = build_gold_mapping(queries)
    df_gold = pd.DataFrame(gold)

    validate_e06(df_queries, df_gold)

    for target_dir in [DATA_DIR, ROOT_PROCESSED]:
        target_dir.mkdir(parents=True, exist_ok=True)
        q_file = target_dir / "e06_benchmark_queries.csv"
        g_file = target_dir / "e06_gold_set.csv"
        df_queries.to_csv(q_file, index=False, encoding="utf-8")
        df_gold.to_csv(g_file, index=False, encoding="utf-8")
        print(f"Saved {len(df_queries)} benchmark queries -> {q_file}")
        print(f"Saved {len(df_gold)} gold evidence records -> {g_file}")

    print("\nSub-experiment Distribution:")
    print("-" * 70)
    print(df_queries["sub_experiment"].value_counts().to_string())
    print("\nQuery Type Distribution:")
    print("-" * 70)
    print(df_queries["query_type"].value_counts().to_string())
    print("=" * 70)


if __name__ == "__main__":
    main()
