"""Tahap 3: Decision-Time Feature Matrix Specification
======================================================
Mengklasifikasikan setiap fitur kandidat ke dalam tahapan keputusan:
- PRE_DRAFT     : Tersedia sebelum draft dimulai (base attributes, past patch notes, pre-match historical stats).
- DURING_DRAFT  : Terbentuk secara sekuensial selama proses draft turn 1..20.
- PRE_MATCH     : Terbentuk lengkap setelah turn 20 selesai, sebelum match dimulai.
- POST_MATCH    : Dihasilkan selama atau setelah pertandingan (STRICTLY FORBIDDEN FOR PREDICTION).
- UNKNOWN       : Tidak memiliki definisi temporal yang jelas.

Output: reports/decision_time_feature_matrix.csv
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
logger = logging.getLogger("DecisionTimeFeatures")


def build_decision_time_matrix() -> pd.DataFrame:
    logger.info("Classifying candidate features by decision stage...")

    df_dict = pd.read_csv(REPORTS_DIR / "feature_dictionary.csv")
    df_feat = pd.read_csv(PROCESSED_DIR / "candidate_features.csv")

    rows = []

    for col in df_feat.columns:
        if col in ["match_id", "series_id", "patch_version"]:
            continue

        fname = col

        if fname == "is_blue_win":
            stage = "POST_MATCH"
            allowed = False
            leakage = "CRITICAL_TARGET"
            reason = "Target biner eksplisit. Dilarang masuk ke feature vector X."
        elif "has_" in fname or "distinct_role" in fname or "duplicate_roles" in fname:
            stage = "PRE_MATCH"
            allowed = True
            leakage = "NONE"
            reason = "Dihitung dari kombinasi 5 hero yang telah di-pick tim sebelum match dimulai."
        elif "tier_" in fname:
            stage = "PRE_DRAFT"
            allowed = True
            leakage = "LOW_IF_HISTORICAL"
            reason = "Menggunakan tier snapshot resmi sebelum tanggal pertandingan."
        elif "base_hp" in fname or "phys_atk" in fname:
            stage = "PRE_DRAFT"
            allowed = True
            leakage = "NONE"
            reason = "Base stats statis level-1 dari database hero. Bebas kebocoran."
        elif "pro_wr" in fname or "pro_contest" in fname:
            stage = "PRE_DRAFT"
            allowed = True
            leakage = "MEDIUM_IN_SAMPLE"
            reason = "Wajib menggunakan expanding historical window atau OOF agar tidak bocor in-sample."
        elif "buffed" in fname or "nerfed" in fname or "adjusted" in fname:
            stage = "PRE_DRAFT"
            allowed = True
            leakage = "NONE"
            reason = "Berasal dari official patch notes aktif yang dirilis sebelum pertandingan."
        elif "counter_hits" in fname or "meta_strength" in fname:
            stage = "PRE_MATCH"
            allowed = True
            leakage = "LOW_HISTORICAL"
            reason = "Dihitung dari relasi head-to-head 5v5 menggunakan matriks counter historis."
        else:
            stage = "PRE_MATCH"
            allowed = True
            leakage = "LOW"
            reason = "Fitur komposisi pre-match umum."

        rows.append({
            "feature_name": fname,
            "decision_stage": stage,
            "allowed_for_prediction": allowed,
            "leakage_risk": leakage,
            "reason": reason,
        })

    # Include forbidden post-match variables as well for governance transparency
    post_match_vars = [
        ("duration_seconds", "POST_MATCH", False, "FORBIDDEN", "Durasi pertandingan hanya diketahui setelah match usai."),
        ("winner_team_name", "POST_MATCH", False, "FORBIDDEN", "Identitas tim pemenang."),
        ("winner_side", "POST_MATCH", False, "FORBIDDEN", "Sisi tim pemenang."),
        ("series_score", "POST_MATCH", False, "FORBIDDEN", "Skor seri pertandingan pasca game."),
    ]
    for name, stg, allw, lkg, rsn in post_match_vars:
        rows.append({
            "feature_name": name,
            "decision_stage": stg,
            "allowed_for_prediction": allw,
            "leakage_risk": lkg,
            "reason": rsn,
        })

    df_matrix = pd.DataFrame(rows)
    out_path = REPORTS_DIR / "decision_time_feature_matrix.csv"
    df_matrix.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved Decision-Time Feature Matrix: %s (%d features evaluated)", out_path, len(df_matrix))
    return df_matrix


def main():
    print()
    print("=" * 70)
    print("TAHAP 3: DECISION-TIME FEATURE MATRIX")
    print("=" * 70)
    print()

    df_m = build_decision_time_matrix()

    print("DECISION STAGE BREAKDOWN:")
    print("-" * 70)
    print(df_m["decision_stage"].value_counts().to_string())
    print("-" * 70)
    print("ALLOWED FOR PREDICTION:")
    print(df_m["allowed_for_prediction"].value_counts().to_string())
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
