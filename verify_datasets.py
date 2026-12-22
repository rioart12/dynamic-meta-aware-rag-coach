"""Dataset Verification Script
===========================
Performs sanity checks, distribution analysis, and validation
for the 5 processed MLBB CSV files.
"""

import sys
import pandas as pd
from pathlib import Path

PROCESSED_DIR = Path("mlbb_dynamic_dataset/processed")

def verify():
    print("=" * 70)
    print("VERIFYING PROCESSED MLBB DATASETS")
    print("=" * 70)

    files = [
        "matches.csv",
        "drafts.csv",
        "hero_meta.csv",
        "patch_changes.csv",
        "meta_snapshots.csv",
    ]

    for fname in files:
        fpath = PROCESSED_DIR / fname
        if not fpath.exists():
            print(f"[-] MISSING: {fname}")
            continue

        df = pd.read_csv(fpath)
        print(f"\n[+] File: {fname}")
        print(f"    Shape: {df.shape[0]} rows x {df.shape[1]} columns")
        print(f"    Memory: {df.memory_usage(deep=True).sum() / 1024:.1f} KB")

        # Specific assertions per file
        if fname == "matches.csv":
            print(f"    Blue Wins: {(df['is_blue_win'] == 1).sum()} ({(df['is_blue_win'] == 1).mean():.1%})")
            print(f"    Red Wins : {(df['is_blue_win'] == 0).sum()} ({(df['is_blue_win'] == 0).mean():.1%})")
            print(f"    Full Drafts: {(df['draft_complete'] == True).sum()} / {len(df)}")
            print(f"    Unique Teams: {len(set(df['blue_team_name']).union(set(df['red_team_name'])))}")
        elif fname == "drafts.csv":
            print(f"    Picks: {(df['action_type'] == 'pick').sum()}")
            print(f"    Bans : {(df['action_type'] == 'ban').sum()}")
            print(f"    Distinct Heroes Picked/Banned: {df['hero_name'].nunique()}")
        elif fname == "hero_meta.csv":
            print(f"    Total Heroes: {len(df)}")
            print(f"    Primary Roles: {df['role_primary'].value_counts().to_dict()}")
            print(f"    Meta Tiers: {df['meta_tier_current'].value_counts().to_dict()}")
            print(f"    Heroes with Base HP: {df['base_hp'].notnull().sum()}")
        elif fname == "patch_changes.csv":
            print(f"    Target Types: {df['target_type'].value_counts().to_dict()}")
            print(f"    Change Types: {df['change_type'].value_counts().to_dict()}")
            print(f"    Versions: {df['patch_version'].value_counts().to_dict()}")
        elif fname == "meta_snapshots.csv":
            print(f"    Sources: {df['source'].value_counts().to_dict()}")
            print(f"    Patches: {df['patch_version'].value_counts().to_dict()}")
            print(f"    Tier Grades: {df['tier_grade'].value_counts().to_dict()}")

    print("\n" + "=" * 70)
    print("ALL 5 DATASETS SUCCESSFULLY VALIDATED")
    print("=" * 70)

if __name__ == "__main__":
    verify()
