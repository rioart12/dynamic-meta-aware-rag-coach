"""Tahap 13: Patch Coverage & Longitudinal Distribution Analysis
================================================================
Menghitung sebaran pertandingan kompetitif lintas versi patch:
- patch
- match_count
- tournament_count
- season_count
- source_count
- date_min
- date_max
- complete_match_count

Menghasilkan:
- reports/patch_coverage.csv
- reports/figures/patch_distribution.png
"""

from __future__ import annotations

import logging
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ============================================================
# PATHS & SETUP
# ============================================================
BASE_DIR = Path(".")
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("PatchCoverage")


def analyze_patch_coverage() -> pd.DataFrame:
    logger.info("Computing multi-patch coverage metrics...")

    df = pd.read_csv(PROCESSED_DIR / "matches_extended.csv")

    rows = []
    for patch, grp in df.groupby("patch_version"):
        rows.append({
            "patch_version": patch,
            "match_count": len(grp),
            "tournament_count": grp["tournament_name"].nunique(),
            "season_count": grp["season"].nunique(),
            "source_count": grp["source"].nunique(),
            "date_min": grp["date_iso"].min()[:10],
            "date_max": grp["date_iso"].max()[:10],
            "complete_match_count": grp["draft_complete"].sum(),
            "tournaments": "; ".join(grp["tournament_name"].unique()),
        })

    df_cov = pd.DataFrame(rows).sort_values(by="date_min").reset_index(drop=True)

    out_csv = REPORTS_DIR / "patch_coverage.csv"
    df_cov.to_csv(out_csv, index=False, encoding="utf-8")
    logger.info("Saved patch coverage metrics: %s (%d patches)", out_csv, len(df_cov))

    # Generate Visualization Figure
    logger.info("Plotting patch distribution figure...")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)

    palette = sns.color_palette("viridis", len(df_cov))
    bars = ax.bar(df_cov["patch_version"], df_cov["match_count"], color=palette, edgecolor="black", width=0.55)

    ax.set_title("Distribution of Professional Matches Across Game Patches (2023 - 2024)", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Patch Version (Chronological Order)", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Total Verified Matches", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylim(0, max(df_cov["match_count"]) + 15)

    # Value labels
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    out_fig = FIGURES_DIR / "patch_distribution.png"
    fig.savefig(out_fig)
    plt.close(fig)
    logger.info("Saved patch distribution figure: %s", out_fig)

    return df_cov


def main():
    print()
    print("=" * 70)
    print("TAHAP 13: PATCH COVERAGE ANALYSIS")
    print("=" * 70)
    print()

    df_cov = analyze_patch_coverage()

    cols = ["patch_version", "match_count", "date_min", "date_max", "complete_match_count", "tournaments"]
    print(df_cov[cols].to_string(index=False))
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
