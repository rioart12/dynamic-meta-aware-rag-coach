"""Tahap 2: Exploratory Data Analysis (EDA)
=========================================
Analisis empiris menyeluruh terhadap:
- Match & Side Win Distribution
- Draft Sequences, Hero Presence, First-Pick/First-Ban Priority
- Pick-Win Statistical Association (non-causal)
- Patch Balance Distributions (Buffs/Nerfs/Revamps)
- Meta Tier Characteristics

Generates visualization figures into reports/figures/.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ============================================================
# SETUP & PATHS
# ============================================================
BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("MLBB-EDA")

# Set consistent matplotlib styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def plot_match_and_sides(df_matches: pd.DataFrame) -> None:
    logger.info("Generating Figure 1: Match and Sides Win Distribution...")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    # 1. Side Win Distribution
    side_counts = df_matches["winner_side"].value_counts()
    colors = ["#3498db" if s == "blue" else "#e74c3c" for s in side_counts.index]
    bars = axes[0].bar(side_counts.index.str.title(), side_counts.values, color=colors, width=0.5, edgecolor="black")
    axes[0].set_title("Match Win Distribution by Map Side (M5 Knockout)", fontsize=12, fontweight="bold", pad=12)
    axes[0].set_ylabel("Number of Wins", fontsize=11)
    axes[0].set_ylim(0, max(side_counts.values) + 8)

    for bar in bars:
        h = bar.get_height()
        pct = (h / len(df_matches)) * 100
        axes[0].annotate(f"{h} ({pct:.1f}%)", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontweight="bold")

    # 2. Duration Distribution by Winner Side
    df_matches["duration_min"] = df_matches["duration_seconds"] / 60.0
    sns.boxplot(data=df_matches, x="winner_side", y="duration_min", palette=["#3498db", "#e74c3c"], ax=axes[1], width=0.4)
    sns.stripplot(data=df_matches, x="winner_side", y="duration_min", color="black", alpha=0.5, jitter=0.2, ax=axes[1])
    axes[1].set_title("Match Duration (Minutes) by Winner Side", fontsize=12, fontweight="bold", pad=12)
    axes[1].set_xlabel("Winner Side", fontsize=11)
    axes[1].set_ylabel("Duration (Minutes)", fontsize=11)
    axes[1].set_xticklabels(["Blue Side", "Red Side"])

    plt.tight_layout()
    out_path = FIG_DIR / "01_match_win_and_sides.png"
    plt.savefig(out_path)
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_top_contested_heroes(df_drafts: pd.DataFrame) -> None:
    logger.info("Generating Figure 2: Top Contested Heroes (Picks vs Bans)...")
    picks = df_drafts[df_drafts["action_type"] == "pick"]["hero_name"].value_counts()
    bans = df_drafts[df_drafts["action_type"] == "ban"]["hero_name"].value_counts()

    df_presence = pd.DataFrame({"Picks": picks, "Bans": bans}).fillna(0)
    df_presence["Total"] = df_presence["Picks"] + df_presence["Bans"]
    top_15 = df_presence.sort_values(by="Total", ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
    y_pos = np.arange(len(top_15))
    ax.barh(y_pos, top_15["Picks"], color="#2ecc71", label="Picks", edgecolor="black", height=0.65)
    ax.barh(y_pos, top_15["Bans"], left=top_15["Picks"], color="#e67e22", label="Bans", edgecolor="black", height=0.65)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_15.index, fontsize=10, fontweight="bold")
    ax.set_xlabel("Contest Frequency (Picks + Bans out of 57 Games)", fontsize=11)
    ax.set_title("Top 15 Most Contested Heroes in Tournament Meta (M5 Knockout)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True)

    for i, (name, row) in enumerate(top_15.iterrows()):
        tot = int(row["Total"])
        pct = (tot / 57.0) * 100
        ax.annotate(f"{tot} ({pct:.0f}%)", xy=(tot, i), xytext=(4, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=9, fontweight="bold")

    ax.set_xlim(0, 65)
    plt.tight_layout()
    out_path = FIG_DIR / "02_top_contested_heroes.png"
    plt.savefig(out_path)
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_pick_vs_win(df_drafts: pd.DataFrame) -> None:
    logger.info("Generating Figure 3: Pick Frequency vs Observed Win Rate...")
    picks = df_drafts[df_drafts["action_type"] == "pick"]
    hero_stats = picks.groupby("hero_name").agg(
        total_picks=("is_team_winner", "count"),
        wins=("is_team_winner", "sum"),
    )
    hero_stats["win_rate"] = hero_stats["wins"] / hero_stats["total_picks"]
    # Filter heroes with at least 3 picks for statistical meaningfulness
    filtered = hero_stats[hero_stats["total_picks"] >= 3].copy()

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    scatter = ax.scatter(
        filtered["total_picks"],
        filtered["win_rate"] * 100,
        s=filtered["total_picks"] * 25,
        c=filtered["win_rate"] * 100,
        cmap="viridis",
        edgecolor="black",
        alpha=0.85,
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Win Rate (%)", fontsize=10)

    # Reference 50% line
    ax.axhline(50, color="red", linestyle="--", alpha=0.7, label="50% Baseline")

    # Annotate prominent heroes
    for name, row in filtered.iterrows():
        if row["total_picks"] >= 10 or row["win_rate"] >= 0.70 or row["win_rate"] <= 0.30:
            ax.annotate(
                name,
                xy=(row["total_picks"], row["win_rate"] * 100),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_title("Observed Pick Count vs. Win Rate (Sample >= 3 Matches)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Picks in Tournament", fontsize=11)
    ax.set_ylabel("Observed Win Rate (%)", fontsize=11)
    ax.set_ylim(-5, 105)

    # Non-causal notice
    ax.text(
        0.02, 0.04,
        "Note: Observed statistical association; does NOT imply pick priority causes victory.\nWin rate is influenced by team strength, draft synergy, and opponent matchup.",
        transform=ax.transAxes,
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#ced4da"),
    )

    plt.tight_layout()
    out_path = FIG_DIR / "03_pick_frequency_vs_winrate.png"
    plt.savefig(out_path)
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_first_pick_ban_priority(df_drafts: pd.DataFrame) -> None:
    logger.info("Generating Figure 4: Phase 1 Priority (First Bans & Picks)...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    # Phase 1 Bans (Turn order 1-6)
    p1_bans = df_drafts[(df_drafts["action_type"] == "ban") & (df_drafts["phase"] == 1)]
    top_bans = p1_bans["hero_name"].value_counts().head(8)

    bars1 = axes[0].barh(top_bans.index[::-1], top_bans.values[::-1], color="#e74c3c", edgecolor="black")
    axes[0].set_title("Top Priority Phase 1 Bans (Actions 1–6)", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_xlabel("Ban Count", fontsize=10)
    for b in bars1:
        axes[0].annotate(f"{int(b.get_width())}", xy=(b.get_width(), b.get_y() + b.get_height() / 2),
                         xytext=(4, 0), textcoords="offset points", va="center", fontweight="bold")

    # Phase 1 Picks (Turn order 7-12)
    p1_picks = df_drafts[(df_drafts["action_type"] == "pick") & (df_drafts["phase"] == 1)]
    top_picks = p1_picks["hero_name"].value_counts().head(8)

    bars2 = axes[1].barh(top_picks.index[::-1], top_picks.values[::-1], color="#3498db", edgecolor="black")
    axes[1].set_title("Top Priority Phase 1 Picks (Actions 7–12)", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_xlabel("Pick Count", fontsize=10)
    for b in bars2:
        axes[1].annotate(f"{int(b.get_width())}", xy=(b.get_width(), b.get_y() + b.get_height() / 2),
                         xytext=(4, 0), textcoords="offset points", va="center", fontweight="bold")

    plt.tight_layout()
    out_path = FIG_DIR / "04_first_pick_and_ban_priority.png"
    plt.savefig(out_path)
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_patch_adjustments(df_patches: pd.DataFrame) -> None:
    logger.info("Generating Figure 5: Patch Balance Adjustments Breakdown...")
    summary = df_patches.groupby(["patch_version", "change_type"]).size().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    summary.plot(kind="bar", stacked=True, ax=ax, colormap="Set2", edgecolor="black", width=0.55)

    ax.set_title("Balance Adjustments by Type Across Patches", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Game Patch Version", fontsize=11)
    ax.set_ylabel("Adjustment Count", fontsize=11)
    ax.legend(title="Adjustment Type", frameon=True)
    plt.xticks(rotation=0)

    for c in ax.containers:
        ax.bar_label(c, label_type="center", fontsize=8, color="white", fontweight="bold")

    plt.tight_layout()
    out_path = FIG_DIR / "05_patch_adjustments_breakdown.png"
    plt.savefig(out_path)
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_meta_tiers(df_hero_meta: pd.DataFrame) -> None:
    logger.info("Generating Figure 6: Current Meta Tier Distribution...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    tier_order = ["S", "A", "B", "C", "D"]
    counts = df_hero_meta["meta_tier_current"].value_counts().reindex(tier_order, fill_value=0)
    colors = ["#f1c40f", "#e67e22", "#3498db", "#95a5a6", "#7f8c8d"]

    bars = axes[0].bar(counts.index, counts.values, color=colors, edgecolor="black", width=0.55)
    axes[0].set_title("Distribution of Heroes Across Meta Tiers", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_xlabel("Meta Tier Grade", fontsize=10)
    axes[0].set_ylabel("Number of Heroes", fontsize=10)

    for bar in bars:
        h = bar.get_height()
        axes[0].annotate(f"{h}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontweight="bold")

    # Role distribution in top tiers (S and A)
    top_meta = df_hero_meta[df_hero_meta["meta_tier_current"].isin(["S", "A"])]
    role_counts = top_meta["role_primary"].value_counts()
    axes[1].pie(role_counts.values, labels=role_counts.index, autopct="%1.1f%%",
                startangle=140, colors=sns.color_palette("pastel"))
    axes[1].set_title("Role Distribution in Top Tier Meta (S + A Tiers)", fontsize=11, fontweight="bold", pad=10)

    plt.tight_layout()
    out_path = FIG_DIR / "06_meta_tier_distribution.png"
    plt.savefig(out_path)
    plt.close()
    logger.info("Saved: %s", out_path)


def main():
    print()
    print("=" * 70)
    print("TAHAP 2: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)
    print()

    df_matches = pd.read_csv(DATA_DIR / "matches.csv")
    df_drafts = pd.read_csv(DATA_DIR / "drafts.csv")
    df_hero_meta = pd.read_csv(DATA_DIR / "hero_meta.csv")
    df_patches = pd.read_csv(DATA_DIR / "patch_changes.csv")

    plot_match_and_sides(df_matches)
    plot_top_contested_heroes(df_drafts)
    plot_pick_vs_win(df_drafts)
    plot_first_pick_ban_priority(df_drafts)
    plot_patch_adjustments(df_patches)
    plot_meta_tiers(df_hero_meta)

    print()
    print("=" * 70)
    print("EDA COMPLETED SUCCESSFULLY")
    print(f"Generated 6 visualization figures in: {FIG_DIR.resolve()}")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
