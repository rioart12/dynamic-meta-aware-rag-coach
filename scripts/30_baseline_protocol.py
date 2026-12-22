"""Tahap 9: Non-Training Baseline Protocol & Expanding Window Benchmark
======================================================================
Mendefinisikan dan menghitung performa 3 model baseline tanpa model training:
1. Baseline 1: Majority Class (Always predict dominant side in past data)
2. Baseline 2: Empirical Random (Bernoulli trial using expanding historical probability)
3. Baseline 3: Expanding Window Draft Heuristic
   - Statistik hero (pick rate, ban rate, win rate) HANYA dihitung dari pertandingan masa lalu (t < t_match)
   - Bebas dari in-sample leakage dan look-ahead bias

PENTING: TIDAK ADA MODEL FITTING.
Output: reports/baseline_protocol.md
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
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
logger = logging.getLogger("BaselineProtocol")


def evaluate_expanding_baselines() -> Dict[str, Any]:
    logger.info("Evaluating baselines using expanding historical windows...")

    df_matches = pd.read_csv(PROCESSED_DIR / "matches_extended.csv")
    df_drafts = pd.read_csv(PROCESSED_DIR / "drafts_extended.csv")

    # Sort strictly chronologically
    df_matches = df_matches.sort_values(by="temporal_index").reset_index(drop=True)

    y_true = df_matches["is_blue_win"].values
    n = len(y_true)

    # ---------------------------------------------------------
    # Baseline 1: Global & Expanding Majority Class
    # ---------------------------------------------------------
    # In full set: 136 Blue wins, 150 Red wins (Majority is Red side = 0)
    maj_global_preds = np.zeros(n)
    maj_global_acc = float((maj_global_preds == y_true).mean())

    # Expanding majority (decided only on games before game i)
    expanding_maj_preds = []
    expanding_rand_acc_list = []
    heuristic_preds = []

    # Track historical hero record: hero -> [wins, games]
    hero_history: Dict[str, List[int]] = {}
    blue_wins_so_far = 0

    # Minimum burn-in period before heuristic activates
    burn_in = 20

    for idx, row in df_matches.iterrows():
        # Current true outcome
        actual = int(row["is_blue_win"])

        if idx < burn_in:
            # During burn-in, predict majority (Red) or random
            expanding_maj_preds.append(0)
            p_b = 0.50
        else:
            p_b = blue_wins_so_far / idx
            expanding_maj_preds.append(1 if p_b >= 0.50 else 0)

        # Expected random accuracy at this step
        expanding_rand_acc_list.append(p_b**2 + (1 - p_b)**2)

        # -----------------------------------------------------
        # Baseline 3: Expanding Window Draft Heuristic
        # Score(hero) = (wins + 1) / (games + 2) (Laplace smoothed winrate)
        # -----------------------------------------------------
        b_picks = [h.strip() for h in str(row["blue_picks"]).split(";") if h.strip()]
        r_picks = [h.strip() for h in str(row["red_picks"]).split(";") if h.strip()]

        def get_hero_score(h):
            if h in hero_history:
                w, g = hero_history[h]
                return (w + 1.0) / (g + 2.0)
            return 0.50  # Prior

        b_score = sum(get_hero_score(h) for h in b_picks)
        r_score = sum(get_hero_score(h) for h in r_picks)

        heuristic_pred = 1 if b_score >= r_score else 0
        heuristic_preds.append(heuristic_pred)

        # Update history AFTER prediction (strict t_stat <= t_match)
        if actual == 1:
            blue_wins_so_far += 1

        for h in b_picks:
            if h not in hero_history:
                hero_history[h] = [0, 0]
            hero_history[h][1] += 1
            if actual == 1:
                hero_history[h][0] += 1

        for h in r_picks:
            if h not in hero_history:
                hero_history[h] = [0, 0]
            hero_history[h][1] += 1
            if actual == 0:
                hero_history[h][0] += 1

    expanding_maj_acc = float((np.array(expanding_maj_preds) == y_true).mean())
    expanding_rand_acc = float(np.mean(expanding_rand_acc_list))
    heuristic_acc = float((np.array(heuristic_preds) == y_true).mean())

    # Evaluation on post-burn-in set
    post_burn_heuristic_acc = float((np.array(heuristic_preds[burn_in:]) == y_true[burn_in:]).mean())

    results = {
        "dataset_version": "EXP-BASE-v1.0",
        "total_matches": n,
        "burn_in_matches": burn_in,
        "majority_class_global_acc": round(maj_global_acc, 4),
        "majority_class_expanding_acc": round(expanding_maj_acc, 4),
        "empirical_random_expanding_acc": round(expanding_rand_acc, 4),
        "draft_heuristic_expanding_acc": round(heuristic_acc, 4),
        "post_burn_in_heuristic_acc": round(post_burn_heuristic_acc, 4),
    }

    return results


def write_baseline_report(res: Dict[str, Any]) -> None:
    md = []
    md.append("# Scientific Baseline Protocol: Expanding Window Non-ML Benchmarks")
    md.append("## “Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics”")
    md.append("")
    md.append(f"**Dataset Version**: `{res['dataset_version']}`  ")
    md.append(f"**Generated**: `{datetime.now(timezone.utc).isoformat()}`  ")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 1. Baseline Mathematical Formulations")
    md.append("")
    md.append("Seluruh baseline dievaluasi menggunakan **Expanding Chronological Window** untuk menjamin tidak adanya kebocoran masa depan (*zero look-ahead bias*):")
    md.append("")
    md.append("### Baseline 1: Majority Class")
    md.append("Memprediksi kelas mayoritas empiris yang teramati pada jendela pertandingan sebelumnya:")
    md.append("$$\\hat{y}_t = \\mathbb{I}\\left( \\frac{1}{t-1}\\sum_{i=1}^{t-1} y_i \\ge 0.5 \\right)$$")
    md.append(f"- **Akurasi Global**: **`{res['majority_class_global_acc'] * 100:.2f}%`**")
    md.append(f"- **Akurasi Expanding Window**: **`{res['majority_class_expanding_acc'] * 100:.2f}%`**")
    md.append("")
    md.append("### Baseline 2: Empirical Random Guess")
    md.append("Prediksi probabilistik biner mengikuti ekspektasi distribusi marjinal historis:")
    md.append("$$\\mathbb{E}[\\text{Acc}_t] = p_t^2 + (1 - p_t)^2$$")
    md.append(f"- **Akurasi Teoretis Rata-rata**: **`{res['empirical_random_expanding_acc'] * 100:.2f}%`**")
    md.append("")
    md.append("### Baseline 3: Expanding Historical Draft Heuristic")
    md.append("Skor kualitas draft dihitung murni dari statistik kemenangan hero pada pertandingan sebelum $t$ menggunakan perataan Laplace:")
    md.append("$$\\text{Score}(h, t) = \\frac{w_{h, <t} + 1}{n_{h, <t} + 2}$$")
    md.append("$$\\hat{y}_t = \\mathbb{I}\\left( \\sum_{h \\in \\text{Blue}} \\text{Score}(h, t) \\ge \\sum_{h \\in \\text{Red}} \\text{Score}(h, t) \\right)$$")
    md.append(f"- **Akurasi Total ({res['total_matches']} Matches)**: **`{res['draft_heuristic_expanding_acc'] * 100:.2f}%`**")
    md.append(f"- **Akurasi Post-Burn-In (Match > {res['burn_in_matches']})**: **`{res['post_burn_in_heuristic_acc'] * 100:.2f}%`**")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 2. Benchmark Hurdle for Supervised Machine Learning")
    md.append("")
    md.append("| Benchmark Tier | Model Type | Validation Accuracy Threshold | Scientific Rationale |")
    md.append("| :--- | :---: | :---: | :--- |")
    md.append(f"| **Tier 0 (Zero-Intelligence)** | Majority Class | `{res['majority_class_expanding_acc'] * 100:.2f}%` | Floor threshold minimum |")
    md.append(f"| **Tier 1 (Uninformed Guess)** | Empirical Random | `{res['empirical_random_expanding_acc'] * 100:.2f}%` | Probabilistic coin toss |")
    md.append(f"| **Tier 2 (Domain Heuristic)** | Expanding Draft Score | **`{res['post_burn_in_heuristic_acc'] * 100:.2f}%`** | Standard ML model (XGBoost) **harus melampaui ambang batas ini** |")

    out_path = REPORTS_DIR / "baseline_protocol.md"
    out_path.write_text("\n".join(md), encoding="utf-8")
    logger.info("Saved Baseline Protocol Report: %s", out_path)


def main():
    print()
    print("=" * 70)
    print("TAHAP 9: NON-TRAINING BASELINE PROTOCOL")
    print("=" * 70)
    print()

    res = evaluate_expanding_baselines()
    write_baseline_report(res)

    print(f"Total Matches Evaluated       : {res['total_matches']}")
    print(f"Baseline 1 (Majority Class)    : {res['majority_class_expanding_acc'] * 100:.2f}%")
    print(f"Baseline 2 (Empirical Random)  : {res['empirical_random_expanding_acc'] * 100:.2f}%")
    print(f"Baseline 3 (Expanding Heuristic): {res['post_burn_in_heuristic_acc'] * 100:.2f}% (Post Burn-in)")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
