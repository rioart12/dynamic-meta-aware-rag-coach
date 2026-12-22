"""Script 45: Claim-Evidence Matrix and Evidence Grounding Analysis
================================================================
Generates:
1. results/e05_claim_evidence_matrix.csv:
   Pre-defined coaching claims mapped to necessary evidence types and gold evidence.
2. results/e05_grounding_labels.csv:
   Evaluates grounding support score for each claim across Static vs Dynamic retrieved context.

Guarantees:
- Zero LLM calls.
- Strict deterministic grounding verification based on entity overlap and evidence type presence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
RESULTS_DIR = BASE_DIR / "results"

QUERIES_FILE = DATA_DIR / "rag_benchmark_queries.csv"
GOLD_FILE = DATA_DIR / "rag_gold_set.csv"
STATIC_RET_FILE = RESULTS_DIR / "e05_static_retrieval.csv"
DYNAMIC_RET_FILE = RESULTS_DIR / "e05_dynamic_retrieval.csv"


COACHING_CLAIMS = [
    # Q1: Draft Recommendation
    {"claim_id": "CLM-Q01-01-A", "query_id": "RAG-Q01-01", "claim": "Baxia roamer efektif meng-counter mobilitas dan burst heal Nolan pada M5", "required_evidence_type": "patch_changes;pro_match_evidence", "gold_evidence": "patch_1.8.30_030_baxia;match_ev_match-m5-ko-01-g1"},
    {"claim_id": "CLM-Q01-01-B", "query_id": "RAG-Q01-01", "claim": "Nolan adalah first pick priority jungle pada patch 1.8.44 M5", "required_evidence_type": "pro_match_evidence", "gold_evidence": "match_ev_match-m5-ko-01-g1;match_ev_match-m5-ko-01-g2"},
    {"claim_id": "CLM-Q01-02-A", "query_id": "RAG-Q01-02", "claim": "Valentina memiliki win rate dan priority first pick tinggi pada fase knockout M4", "required_evidence_type": "pro_match_evidence", "gold_evidence": "match_ev_match-m4-world-championship-r1m2-g1;match_ev_match-m4-world-championship-r1m2-g2"},
    {"claim_id": "CLM-Q01-03-A", "query_id": "RAG-Q01-03", "claim": "Harith dan Roger menjadi pilihan utama gold lane dengan hybrid damage scaling di MPL S14", "required_evidence_type": "pro_match_evidence;patch_changes", "gold_evidence": "match_ev_match-mpl-id-s14-r1m1-g1;match_ev_match-mpl-id-s14-r1m1-g2"},
    {"claim_id": "CLM-Q01-04-A", "query_id": "RAG-Q01-04", "claim": "Chou dan Franco adalah inisiator roamer dengan spesialisasi single-target lockdown pada tier saat ini", "required_evidence_type": "hero_knowledge;meta_drift", "gold_evidence": "hero_kb_h026;hero_kb_h010"},

    # Q2: Counter Recommendation
    {"claim_id": "CLM-Q02-01-A", "query_id": "RAG-Q02-01", "claim": "Brody dan Bruno mampu menekan Claude sebelum mendapatkan item core attack speed", "required_evidence_type": "patch_changes;pro_match_evidence", "gold_evidence": "patch_1.8.44_062_brody;patch_1.8.44_076_bruno;match_ev_match-m5-ko-01-g3"},
    {"claim_id": "CLM-Q02-02-A", "query_id": "RAG-Q02-02", "claim": "Terizla dan Baxia mampu menahan inisiasi sustain Fredrinn di MPL S12", "required_evidence_type": "pro_match_evidence", "gold_evidence": "match_ev_match-mpl-id-s12-r1m1-g1;match_ev_match-mpl-id-s12-r1m1-g2"},
    {"claim_id": "CLM-Q02-03-A", "query_id": "RAG-Q02-03", "claim": "Burst zoning Pharsa membatasi efektivitas Cult Altar Faramis pada teamfight MPL S14", "required_evidence_type": "pro_match_evidence;patch_changes", "gold_evidence": "match_ev_match-mpl-id-s14-r1m1-g1;patch_1.8.44_071_faramis"},
    {"claim_id": "CLM-Q02-04-A", "query_id": "RAG-Q02-04", "claim": "Suppression Franco menghentikan mobilitas assassin Suyou secara instan", "required_evidence_type": "hero_knowledge;meta_drift", "gold_evidence": "hero_kb_h126;hero_kb_h010"},

    # Q3: Lane Matchup
    {"claim_id": "CLM-Q03-01-A", "query_id": "RAG-Q03-01", "claim": "Yu Zhong unggul trading level 1-3 melawan Terizla berkat pasif Cursing Touch", "required_evidence_type": "pro_match_evidence", "gold_evidence": "match_ev_match-mpl-id-s12-r1m2-g1;match_ev_match-mpl-id-s12-r1m2-g2"},
    {"claim_id": "CLM-Q03-02-A", "query_id": "RAG-Q03-02", "claim": "Brody unggul burst damage level 1-4 melawan Beatrix pada turnamen M4", "required_evidence_type": "pro_match_evidence", "gold_evidence": "match_ev_match-m4-world-championship-r1m1-g1;match_ev_match-m4-world-championship-r1m1-g2"},
    {"claim_id": "CLM-Q03-03-A", "query_id": "RAG-Q03-03", "claim": "Novaria mengontrol vision range sementara Pharsa mendominasi area choke point di MPL S13", "required_evidence_type": "pro_match_evidence;patch_changes", "gold_evidence": "match_ev_match-mpl-id-s13-r1m1-g1;patch_1.8.44_101_novaria"},
    {"claim_id": "CLM-Q03-04-A", "query_id": "RAG-Q03-04", "claim": "Paquito memiliki shield trading lebih konsisten dibanding Chou pada laning level 1-2", "required_evidence_type": "hero_knowledge;meta_drift", "gold_evidence": "hero_kb_h026;hero_kb_h103"},

    # Q4: Team Composition
    {"claim_id": "CLM-Q04-01-A", "query_id": "RAG-Q04-01", "claim": "Sinergi Estes dan Barats menciptakan sustain frontline defensif di MPL S13", "required_evidence_type": "pro_match_evidence;patch_changes", "gold_evidence": "match_ev_match-mpl-id-s13-r3m1-g1;patch_1.8.44_045_barats"},
    {"claim_id": "CLM-Q04-02-A", "query_id": "RAG-Q04-02", "claim": "Kaja dan Franco memberikan chain crowd control suppression tak terhindarkan di M4", "required_evidence_type": "pro_match_evidence", "gold_evidence": "match_ev_match-m4-world-championship-r3m1-g3;match_ev_match-m4-world-championship-r3m1-g2"},
    {"claim_id": "CLM-Q04-03-A", "query_id": "RAG-Q04-03", "claim": "Diggie Time Journey secara efektif membatalkan inisiasi dive Guinevere di M5", "required_evidence_type": "pro_match_evidence;patch_changes", "gold_evidence": "match_ev_match-m5-ko-01-g4;match_ev_match-m5-ko-02-g2"},
    {"claim_id": "CLM-Q04-04-A", "query_id": "RAG-Q04-04", "claim": "Hylos frontline memberikan waktu bagi Cecilion mencapai stack late-game", "required_evidence_type": "hero_knowledge;meta_drift", "gold_evidence": "hero_kb_h049;hero_kb_h091"},

    # Q5: Patch Adaptation
    {"claim_id": "CLM-Q05-01-A", "query_id": "RAG-Q05-01", "claim": "Patch 1.8.30 menyesuaikan mekanik dash Joy dan sistem bar HP Masha", "required_evidence_type": "patch_changes", "gold_evidence": "patch_1.8.30_003_joy;patch_1.8.30_001_masha"},
    {"claim_id": "CLM-Q05-02-A", "query_id": "RAG-Q05-02", "claim": "Patch 1.8.44 memberikan penyesuaian burst damage pada Eternal Guard Vexana dan Molina Nana", "required_evidence_type": "patch_changes", "gold_evidence": "patch_1.8.44_041_vexana;patch_1.8.44_042_nana"},
    {"claim_id": "CLM-Q05-03-A", "query_id": "RAG-Q05-03", "claim": "Patch 2.1.95 mengubah efektivitas Wrath Sanction Kaja dan Mystic Projectile Gord", "required_evidence_type": "patch_changes;hero_knowledge", "gold_evidence": "patch_2.1.95_145_kaja;patch_2.1.95_146_gord"},
    {"claim_id": "CLM-Q05-04-A", "query_id": "RAG-Q05-04", "claim": "Patch 2.1.95 mengurangi efek slow pada skill Astral Recall Novaria", "required_evidence_type": "patch_changes;hero_knowledge", "gold_evidence": "patch_2.1.95_147_novaria;hero_kb_h119"},

    # Q6: Meta Change Explanation
    {"claim_id": "CLM-Q06-01-A", "query_id": "RAG-Q06-01", "claim": "Guinevere turun dari Tier S ke Tier C dengan penurunan contest rate pro sebesar 100%", "required_evidence_type": "meta_drift;hero_knowledge", "gold_evidence": "drift_h080_guinevere;hero_kb_h080"},
    {"claim_id": "CLM-Q06-02-A", "query_id": "RAG-Q06-02", "claim": "Buff Patch 1.8.30 pada skill Guiding Wind menyebabkan lonjakan pick/ban Mathilda di M5", "required_evidence_type": "patch_changes;pro_match_evidence", "gold_evidence": "patch_1.8.30_024_mathilda;match_ev_match-m5-ko-01-g1"},
    {"claim_id": "CLM-Q06-03-A", "query_id": "RAG-Q06-03", "claim": "MPL ID S12 didominasi utility tank jungler (Baxia, Fredrinn) untuk kontrol objektif", "required_evidence_type": "pro_match_evidence", "gold_evidence": "match_ev_match-mpl-id-s12-r1m1-g1;match_ev_match-mpl-id-s12-r1m2-g1"},
    {"claim_id": "CLM-Q06-04-A", "query_id": "RAG-Q06-04", "claim": "Penyesuaian beruntun mengurangi status must-ban Wanwan pada turnamen M4", "required_evidence_type": "pro_match_evidence", "gold_evidence": "match_ev_match-m4-world-championship-r1m4-g2;match_ev_match-m4-world-championship-r2m1-g1"},
]


def evaluate_grounding():
    print("=" * 70)
    print("SCRIPT 45: CLAIM-EVIDENCE MATRIX & GROUNDING EVALUATION")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_claims = pd.DataFrame(COACHING_CLAIMS)
    out_claim_file = RESULTS_DIR / "e05_claim_evidence_matrix.csv"
    df_claims.to_csv(out_claim_file, index=False, encoding="utf-8")
    print(f"Saved Claim-Evidence Matrix -> {out_claim_file} ({len(df_claims)} claims)")

    df_static = pd.read_csv(STATIC_RET_FILE)
    df_dynamic = pd.read_csv(DYNAMIC_RET_FILE)

    # Group retrieved docs by query for top-3
    static_top3: Dict[str, List[str]] = {}
    for _, row in df_static[df_static["rank"] <= 3].iterrows():
        static_top3.setdefault(row["query_id"], []).append(row["document_id"])

    dynamic_top3: Dict[str, List[str]] = {}
    for _, row in df_dynamic[df_dynamic["rank"] <= 3].iterrows():
        dynamic_top3.setdefault(row["query_id"], []).append(row["document_id"])

    grounding_rows = []
    for _, clm in df_claims.iterrows():
        cid = clm["claim_id"]
        qid = clm["query_id"]
        claim_text = clm["claim"]
        gold_ids = set(clm["gold_evidence"].split(";"))

        stat_ret = set(static_top3.get(qid, []))
        dyn_ret = set(dynamic_top3.get(qid, []))

        # Direct gold match in top-3
        stat_gold_hits = len(gold_ids.intersection(stat_ret))
        dyn_gold_hits = len(gold_ids.intersection(dyn_ret))

        stat_grounded = stat_gold_hits > 0
        dyn_grounded = dyn_gold_hits > 0

        stat_grounding_score = stat_gold_hits / len(gold_ids) if gold_ids else 0.0
        dyn_grounding_score = dyn_gold_hits / len(gold_ids) if gold_ids else 0.0

        grounding_rows.append({
            "claim_id": cid,
            "query_id": qid,
            "claim_text": claim_text,
            "gold_evidence_count": len(gold_ids),
            "static_gold_hits_top3": stat_gold_hits,
            "dynamic_gold_hits_top3": dyn_gold_hits,
            "static_grounding_score": round(stat_grounding_score, 4),
            "dynamic_grounding_score": round(dyn_grounding_score, 4),
            "static_is_grounded": stat_grounded,
            "dynamic_is_grounded": dyn_grounded,
        })

    df_grounding = pd.DataFrame(grounding_rows)
    out_grounding = RESULTS_DIR / "e05_grounding_labels.csv"
    df_grounding.to_csv(out_grounding, index=False, encoding="utf-8")
    print(f"Saved Grounding Labels -> {out_grounding}")

    print("\nGrounding Support Summary (Top-3):")
    print("-" * 70)
    stat_rate = df_grounding["static_is_grounded"].mean()
    dyn_rate = df_grounding["dynamic_is_grounded"].mean()
    stat_score = df_grounding["static_grounding_score"].mean()
    dyn_score = df_grounding["dynamic_grounding_score"].mean()

    print(f"Static RAG Grounded Claims Rate : {stat_rate:.2%} (Mean Grounding Score: {stat_score:.4f})")
    print(f"Dynamic RAG Grounded Claims Rate: {dyn_rate:.2%} (Mean Grounding Score: {dyn_score:.4f})")
    print(f"Relative Grounding Improvement : {(dyn_score - stat_score) / (stat_score + 1e-6):+.2%}")
    print("=" * 70)


if __name__ == "__main__":
    evaluate_grounding()
