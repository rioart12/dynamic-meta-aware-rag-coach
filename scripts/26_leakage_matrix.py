"""Tahap 4: Final Leakage Matrix Specification
==============================================
Mengevaluasi setiap variabel dan fitur terhadap 4 tingkatan risiko kebocoran data:
- SAFE        : Bebas kebocoran (statis pre-game, role flags, patch notes pra-turnamen).
- CONDITIONAL : Aman HANYA JIKA menggunakan expanding window (t_stat < t_match) atau OOF encoding.
- HIGH_RISK   : Rentan terkontaminasi masa depan jika tidak diaudit ketat (misal tier snapshot tanpa filter tanggal).
- FORBIDDEN   : Dilarang keras masuk input model (target label, durasi, statistik pasca-pertandingan).

Output: reports/final_leakage_matrix.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd

# ============================================================
# PATHS & LOGGING
# ============================================================
BASE_DIR = Path(".")
REPORTS_DIR = BASE_DIR / "reports"
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("LeakageMatrix")


def build_leakage_matrix() -> pd.DataFrame:
    logger.info("Building rigorous leakage matrix across all dataset attributes...")

    df_dec = pd.read_csv(REPORTS_DIR / "decision_time_feature_matrix.csv")

    rows = []

    for _, r in df_dec.iterrows():
        fname = r["feature_name"]
        stg = r["decision_stage"]

        if fname in ["is_blue_win", "winner_side", "winner_team_name", "series_score", "duration_seconds"]:
            risk_category = "FORBIDDEN"
            mitigation = "Eksklusi permanen dari X matrix. Target biner atau variabel pasca-pertandingan."
            verification = "Memastikan kolom tidak masuk ke feature list saat pembuatan pipeline."
        elif "pro_wr" in fname or "pro_contest" in fname:
            risk_category = "CONDITIONAL"
            mitigation = "Wajib dihitung hanya dari turnamen masa lalu (expanding window t < t_match)."
            verification = "Audit temporal timestamp memastikan statistik tidak mengikutsertakan match uji."
        elif "tier_" in fname:
            risk_category = "CONDITIONAL"
            mitigation = "Gunakan tier list snapshot yang dirilis sebelum tanggal match berlangsung."
            verification = "Filter metadata snapshot_date <= match_date."
        elif "counter_hits" in fname or "meta_strength" in fname:
            risk_category = "CONDITIONAL"
            mitigation = "Matriks counter hanya boleh bersumber dari data historis sebelum match."
            verification = "Verifikasi pairwise lookup tidak membaca hasil match berjalan."
        elif "base_hp" in fname or "phys_atk" in fname:
            risk_category = "SAFE"
            mitigation = "Atribut statis bawaan game level-1 dari database hero."
            verification = "Statistik statis tidak berubah selama pertandingan berlangsung."
        elif "buffed" in fname or "nerfed" in fname or "adjusted" in fname:
            risk_category = "SAFE"
            mitigation = "Berasal dari catatan rilis resmi patch yang aktif saat turnamen."
            verification = "Patch notes terbit sebelum pembukaan turnamen."
        elif "has_" in fname or "distinct_role" in fname or "duplicate_roles" in fname:
            risk_category = "SAFE"
            mitigation = "Dihitung murni dari daftar nama hero yang di-pick tim di draft final."
            verification = "Validasi bahwa pick berasal dari layar turn 1..20."
        else:
            risk_category = "SAFE"
            mitigation = "Fitur pre-match standar."
            verification = "Pemeriksaan tanggal dan ketersediaan pre-match."

        rows.append({
            "feature_name": fname,
            "decision_stage": stg,
            "leakage_category": risk_category,
            "mitigation_protocol": mitigation,
            "audit_verification": verification,
        })

    # Add game telemetry forbidden variables for completeness
    in_game_telemetry = [
        ("first_blood_side", "FORBIDDEN", "First blood terjadi di dalam pertandingan setelah match dimulai."),
        ("total_turret_kills", "FORBIDDEN", "Total turret hancur pasca pertandingan."),
        ("total_lord_kills", "FORBIDDEN", "Objektif Lord in-game."),
        ("team_gold_differential", "FORBIDDEN", "Selisih gold in-game."),
    ]
    for name, cat, mit in in_game_telemetry:
        rows.append({
            "feature_name": name,
            "decision_stage": "POST_MATCH",
            "leakage_category": cat,
            "mitigation_protocol": mit,
            "audit_verification": "Variabel telemetri in-game dieliminasi dari sistem input coaching/prediction.",
        })

    df_lkg = pd.DataFrame(rows)
    out_path = REPORTS_DIR / "final_leakage_matrix.csv"
    df_lkg.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved Final Leakage Matrix: %s (%d variables audited)", out_path, len(df_lkg))
    return df_lkg


def main():
    print()
    print("=" * 70)
    print("TAHAP 4: FINAL LEAKAGE MATRIX")
    print("=" * 70)
    print()

    df_lkg = build_leakage_matrix()

    print("LEAKAGE RISK DISTRIBUTION:")
    print("-" * 70)
    print(df_lkg["leakage_category"].value_counts().to_string())
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
