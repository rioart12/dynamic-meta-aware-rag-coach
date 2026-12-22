"""Example XGBoost + RAG MLBB Coaching Pipeline
================================================
Demonstrates how the 5 processed datasets can be loaded and used directly for:
1. XGBoost Draft/Win Prediction (Feature Engineering)
2. LLM RAG Coaching Retrieval (Context Formulation)
"""

from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("mlbb_dynamic_dataset/processed")

def demo_xgboost_features():
    print("=" * 60)
    print("1. XGBOOST FEATURE MATRIX PREPARATION")
    print("=" * 60)

    df_matches = pd.read_csv(DATA_DIR / "matches.csv")
    df_hero_meta = pd.read_csv(DATA_DIR / "hero_meta.csv")

    # Map hero names to statistics
    hero_stats = df_hero_meta.set_index("hero_name")

    features = []
    labels = df_matches["is_blue_win"].values

    for _, row in df_matches.iterrows():
        b_picks = str(row["blue_picks"]).split(";")
        r_picks = str(row["red_picks"]).split(";")

        # Aggregate draft stats: Total HP, Physical Atk, Win Rates
        b_hp = sum(hero_stats.loc[h]["base_hp"] for h in b_picks if h in hero_stats.index)
        r_hp = sum(hero_stats.loc[h]["base_hp"] for h in r_picks if h in hero_stats.index)

        b_wr = np.nanmean([hero_stats.loc[h]["pro_win_rate"] for h in b_picks if h in hero_stats.index])
        r_wr = np.nanmean([hero_stats.loc[h]["pro_win_rate"] for h in r_picks if h in hero_stats.index])

        features.append({
            "match_id": row["match_id"],
            "blue_total_base_hp": b_hp,
            "red_total_base_hp": r_hp,
            "hp_diff": b_hp - r_hp,
            "blue_avg_pro_wr": b_wr if not np.isnan(b_wr) else 0.5,
            "red_avg_pro_wr": r_wr if not np.isnan(r_wr) else 0.5,
            "wr_diff": (b_wr if not np.isnan(b_wr) else 0.5) - (r_wr if not np.isnan(r_wr) else 0.5),
        })

    X = pd.DataFrame(features)
    y = labels

    print(f"Engineered Feature Matrix Shape: {X.shape}")
    print(f"Target Vector (Blue Win) Shape : {y.shape} (Mean win rate: {y.mean():.2%})")
    print("Feature Sample:")
    print(X.head(3).to_string())
    print()


def demo_rag_retrieval(hero_name: str = "Wanwan"):
    print("=" * 60)
    print(f"2. RAG CONTEXT RETRIEVAL FOR: {hero_name}")
    print("=" * 60)

    df_hero = pd.read_csv(DATA_DIR / "hero_meta.csv")
    df_patches = pd.read_csv(DATA_DIR / "patch_changes.csv")

    hero_info = df_hero[df_hero["hero_name"].str.lower() == hero_name.lower()]
    patch_info = df_patches[df_patches["target_name"].str.lower() == hero_name.lower()]

    if hero_info.empty:
        print(f"Hero '{hero_name}' not found.")
        return

    h = hero_info.iloc[0]
    print(f"Hero: {h['hero_name']} ({h['role_primary']}, Lane: {h['lane_primary']})")
    print(f"Current Meta Tier: Tier {h['meta_tier_current']}")
    print(f"Base HP: {h['base_hp']} | Base Phys Atk: {h['base_physical_attack']}")
    print(f"Counters   : {h['top_counters']}")
    print(f"Synergies  : {h['top_synergies']}")
    print()
    print(f"Recorded Patch History ({len(patch_info)} entries):")
    for _, p in patch_info.iterrows():
        print(f"  - Patch {p['patch_version']} ({p['release_date']}) [{p['change_type'].upper()}]:")
        print(f"    Summary: {p['summary'][:100]}...")
        if pd.notnull(p['details']):
            print(f"    Details: {p['details'][:120]}...")
    print()


if __name__ == "__main__":
    demo_xgboost_features()
    demo_rag_retrieval("Wanwan")
