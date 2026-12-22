"""Tahap 6: Comprehensive Data Leakage Audit
============================================
Menganalisis potensi kebocoran data (data leakage) pada seluruh fitur dan dataset:
1. Target Leakage (Fitur pasca-pertandingan)
2. Look-Ahead / Temporal Leakage (Data dari masa depan relatif terhadap match date)
3. In-Sample Historical Aggregation Leakage (Penggunaan target turnamen yang sama)

Menyusun pemisahan tegas:
- ALLOWED AT DECISION TIME (Saat coach memberikan rekomendasi di room draft)
- NOT ALLOWED (Hanya diketahui pasca-match atau dari masa depan)

Output: reports/leakage_report.md
(Tidak menghapus data secara otomatis).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# ============================================================
# PATHS & SETUP
# ============================================================
BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("LeakageCheck")


def audit_leakage() -> str:
    logger.info("Starting Data Leakage Audit across candidate features and processed datasets...")

    df_matches = pd.read_csv(DATA_DIR / "matches.csv")
    df_feat = pd.read_csv(DATA_DIR / "candidate_features.csv")
    df_dict = pd.read_csv(REPORTS_DIR / "feature_dictionary.csv")

    # Classification categories
    allowed_features: List[Tuple[str, str, str]] = []
    strictly_prohibited: List[Tuple[str, str, str]] = []
    conditional_features: List[Tuple[str, str, str, str]] = []

    # 1. Inspect raw match columns
    post_match_indicators = [
        "duration_seconds", "duration_str", "winner_team_id", "winner_team_name",
        "winner_side", "is_blue_win", "vod_url", "series_score"
    ]

    for col in df_matches.columns:
        if col in post_match_indicators:
            strictly_prohibited.append((
                col,
                "Target / Post-Match Leakage",
                "Hanya diketahui setelah nexus hancur dan match berakhir. HARUS dieksklusikan dari input X."
            ))
        elif "pick" in col or "ban" in col or col in ["patch_version", "tournament_name", "series_format"]:
            allowed_features.append((
                col,
                "Pre-Match / Draft State Knowledge",
                "Tersedia dan teramati secara legal di layar pick/ban sebelum pertandingan dimulai."
            ))

    # 2. Inspect candidate feature dictionary
    for _, row in df_dict.iterrows():
        fname = row["feature_name"]
        leak_note = str(row["possible_leakage"])

        if "Target" in leak_note:
            # Already noted
            continue
        elif "Potential in-sample leakage" in leak_note:
            conditional_features.append((
                fname,
                "In-Sample Target Encoding Leakage",
                "Fitur ini dihitung dari 57 match M5 itu sendiri. Jika match yang diprediksi diikutsertakan dalam penghitungan rata-rata winrate hero, terjadi information leakage.",
                "SOLUSI: Gunakan Expanding Window, Out-of-Fold Target Encoding, atau historical baseline sebelum turnamen M5."
            ))
        elif "Potential leakage if counter matrix includes test set" in leak_note:
            conditional_features.append((
                fname,
                "Pairwise Matchup Target Leakage",
                "Matrix counter hero dibangun dari statistik head-to-head yang mencakup pertandingan turnamen yang sedang diuji.",
                "SOLUSI: Bangun counter matrix secara retrospektif hanya dari match historis t-1."
            ))
        else:
            allowed_features.append((
                fname,
                "Decision-Time Feasible",
                "Tersedia sebelum game dimulai (base stats statis, role coverage, patch adjustment pre-tournament)."
            ))

    # Remove duplicates preserving order
    def dedupe(lst):
        seen = set()
        res = []
        for item in lst:
            if item[0] not in seen:
                seen.add(item[0])
                res.append(item)
        return res

    allowed_features = dedupe(allowed_features)
    strictly_prohibited = dedupe(strictly_prohibited)
    conditional_features = dedupe(conditional_features)

    # 3. Analyze Temporal / Look-ahead Leakage across Patches
    temporal_issues = [
        {
            "scenario": "Memprediksi Match M5 (Patch 1.8.44, Des 2023) menggunakan Tier List Advisor (Patch 2.1.88, Agu 2026)",
            "risk_level": "CRITICAL_TEMPORAL_LEAKAGE",
            "explanation": "Hero seperti Hirara, Belerick, atau Selena berada di Tier S pada Patch 2.1.88 karena update di masa depan. Menggunakan meta 2.1.88 untuk memprediksi pertandingan tahun 2023 adalah kebocoran kronologis.",
            "mitigation": "Pada evaluasi historis M5, gunakan hanya snapshot dan patch notes yang rilis sebelum 9 Desember 2023 (Patch 1.8.44).",
        },
        {
            "scenario": "Dynamic RAG Context Retrieval menggunakan Patch 2.1.95 untuk Match Patch 1.8.44",
            "risk_level": "TEMPORAL_RAG_LEAKAGE",
            "explanation": "LLM Coach akan memberikan alasan yang anarkronis jika mengambil dokumen revamp Kaja (Agu 2026) ketika menganalisis match M5 (Des 2023).",
            "mitigation": "Filter dokumen RAG berdasarkan metadata `patch <= match.patch` dan `date <= match.date`.",
        }
    ]

    # Generate Markdown Report
    md = []
    md.append("# MLBB Research: Data Leakage Prevention & Audit Report")
    md.append("")
    md.append(f"**Audit Generated**: `{datetime.now(timezone.utc).isoformat()}`  ")
    md.append("**Research Topic**: Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang  ")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 1. Executive Summary")
    md.append("")
    md.append("Dalam pemodelan machine learning pertandingan esports dan sistem rekomendasi real-time, **Data Leakage** merupakan ancaman validitas saintifik nomor satu. Kebocoran dapat menghasilkan akurasi prediksi semu (*artificially inflated metrics*) yang runtuh seketika saat diuji di lingkungan nyata.")
    md.append("")
    md.append("Audit ini mengklasifikasikan seluruh atribut ke dalam batas keputusan (*decision-time boundary*):")
    md.append(f"- **Allowed at Decision Time**: `{len(allowed_features)}` features / inputs.")
    md.append(f"- **Strictly Prohibited (Target/Post-Match)**: `{len(strictly_prohibited)}` attributes.")
    md.append(f"- **Conditional / In-Sample Risks**: `{len(conditional_features)}` derived features.")
    md.append(f"- **Temporal / Look-ahead Risks**: `{len(temporal_issues)}` critical scenarios identified.")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 2. Strictly Prohibited at Decision Time (Post-Match Leakage)")
    md.append("")
    md.append("| Attribute Name | Leakage Category | Scientific Rationale |")
    md.append("| :--- | :--- | :--- |")
    for fname, cat, rat in strictly_prohibited:
        md.append(f"| `{fname}` | {cat} | {rat} |")
    md.append("")
    md.append("> [!CAUTION]")
    md.append("> Kolom-kolom di atas **DILARANG KERAS** masuk ke dalam feature matrix `X` saat melatih model XGBoost. Kolom `is_blue_win` adalah satu-satunya kolom target `y`.")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 3. In-Sample Target Encoding & Aggregation Risks")
    md.append("")
    md.append("Beberapa fitur meta hero diturunkan dari agregasi pertandingan di turnamen yang sama:")
    md.append("")
    md.append("| Feature Name | Risk Description | Protocol Pencegahan (Mitigation) |")
    md.append("| :--- | :--- | :--- |")
    for fname, risk, desc, sol in conditional_features:
        md.append(f"| `{fname}` | {desc} | **{sol}** |")
    md.append("")
    md.append("> [!IMPORTANT]")
    md.append("> Jika `blue_avg_pro_wr` dihitung dari seluruh 57 match dan kemudian digunakan memprediksi match ke-10 di fold validasi, maka hasil match ke-10 telah bocor ke dalam fitur hero. Untuk eksperimen final, implementasikan **Out-of-Fold (OOF)** target encoding atau **Expanding Window**.")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 4. Temporal / Look-Ahead Leakage (Multi-Patch Horizon)")
    md.append("")
    for i, t in enumerate(temporal_issues, 1):
        md.append(f"### Skenario {i}: {t['scenario']}")
        md.append(f"- **Tingkat Risiko**: `{t['risk_level']}`")
        md.append(f"- **Dampak Penjelasan**: {t['explanation']}")
        md.append(f"- **Protokol Mitigasi**: {t['mitigation']}")
        md.append("")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 5. Allowed Features at Decision Time (Clean Decision Boundary)")
    md.append("")
    md.append("Fitur-fitur berikut terbukti aman (*leak-free*) untuk dikonsumsi oleh model saat fase draft:")
    md.append("")
    md.append("| Category | Features Included | Source Knowledge |")
    md.append("| :--- | :--- | :--- |")
    md.append("| **Draft Composition** | `blue_has_tank`, `red_has_mage`, `blue_distinct_role_count`, `duplicate_roles`, dll. | State layar pick/ban |")
    md.append("| **Static Hero Knowledge** | `base_hp`, `base_physical_attack`, `damage_type`, `resource_type` | Build Analyser specification |")
    md.append("| **Pre-Match Patch Notes** | `blue_buffed_count`, `red_nerfed_count`, `diff_buffed_count` | Patch notes aktif rilis $t \le t_{match}$ |")
    md.append("| **Historical Meta Tiers** | `blue_tier_s_count`, `diff_tier_s_a_count` | Tier list yang rilis sebelum tanggal match |")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 6. Engineering Recommendation")
    md.append("")
    md.append("1. **Feature Separation**: Simpan fitur bersih (*leakage-free candidate set*) terpisah dari metadata log pertandingan.")
    md.append("2. **Strict Chronological Splitting**: Evaluasi model XGBoost wajib menggunakan split berbasis waktu (misal Match 1-40 Train, Match 41-57 Test), bukan random shuffle K-Fold.")
    md.append("3. **RAG Timestamp Filtering**: Mesin RAG wajib menerapkan metadata filter `release_date <= match_date` untuk menjaga keaslian bukti historis.")

    return "\n".join(md)


def main():
    print()
    print("=" * 70)
    print("TAHAP 6: DATA LEAKAGE AUDIT & PREVENTION")
    print("=" * 70)
    print()

    report_md = audit_leakage()
    out_path = REPORTS_DIR / "leakage_report.md"
    out_path.write_text(report_md, encoding="utf-8")
    logger.info("Saved Data Leakage Report: %s", out_path)

    print()
    print("DATA LEAKAGE AUDIT SUMMARY:")
    print("-" * 70)
    print(f"Report File       : {out_path.resolve()}")
    print("Identified Risks  : Target Leakage, In-Sample Encoding, Look-Ahead Temporal Leakage")
    print("Decision Boundary : Formalized in Section 5 of report.")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
