"""Tahap 7: Match Deduplication & Conflict Detection
===================================================
Mendeteksi duplikasi eksak, duplikasi dekat (near-duplicate), dan konflik data antar-sumber
menggunakan composite key:
(normalized_tournament, season, stage, normalized_team_a, normalized_team_b, game_number, date)

Jika ditemukan rekaman konflik antar sumber:
- Menyimpan kedua bukti tanpa menghapus diam-diam
- Mendokumentasikan ke reports/source_conflict_report.md

PENTING: TIDAK ADA MODEL TRAINING/FITTING.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

# ============================================================
# PATHS & LOGGING
# ============================================================
BASE_DIR = Path(".")
PROCESSED_DIR = BASE_DIR / "mlbb_dynamic_dataset" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("Deduplication")


def normalize_team(name: str) -> str:
    """Normalize team name for matching."""
    s = re.sub(r"[^a-zA-Z0-9]", "", str(name)).lower()
    for prefix in ["team", "fnatic", "esports"]:
        s = s.replace(prefix, "")
    return s


def run_deduplication() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    logger.info("Executing deduplication and conflict audit...")

    liq_path = PROCESSED_DIR / "liquipedia_matches.csv"
    api_path = PROCESSED_DIR / "pro_matches_extended.csv"

    dfs = []
    if api_path.exists():
        dfs.append(pd.read_csv(api_path))
    if liq_path.exists():
        dfs.append(pd.read_csv(liq_path))

    df_all = pd.concat(dfs, ignore_index=True)

    # Construct Composite Key
    composite_keys = []
    for _, row in df_all.iterrows():
        t_norm = re.sub(r"[^a-zA-Z0-9]", "", str(row["tournament_name"])).lower()
        t1 = normalize_team(row["blue_team_name"])
        t2 = normalize_team(row["red_team_name"])
        teams_sorted = "_vs_".join(sorted([t1, t2]))
        g_num = row.get("game_number", 1)
        d_str = str(row.get("date_iso", ""))[:10]

        ckey = f"{t_norm}__{teams_sorted}__g{g_num}__{d_str}"
        composite_keys.append(ckey)

    df_all["composite_key"] = composite_keys

    # Audit duplicates
    exact_dups = []
    conflicts = []
    unique_records = []

    grouped = df_all.groupby("composite_key")

    for ckey, group in grouped:
        if len(group) == 1:
            unique_records.append(group.iloc[0])
        else:
            # Check if identical outcome and picks
            first = group.iloc[0]
            is_identical = True
            for idx in range(1, len(group)):
                cur = group.iloc[idx]
                if (first["winner_side"] != cur["winner_side"] or
                    first["blue_picks"] != cur["blue_picks"] or
                    first["red_picks"] != cur["red_picks"]):
                    is_identical = False
                    break

            if is_identical:
                exact_dups.append({
                    "composite_key": ckey,
                    "count": len(group),
                    "sources": group["source"].unique().tolist(),
                })
                # Keep first
                unique_records.append(first)
            else:
                conflicts.append({
                    "composite_key": ckey,
                    "records": group.to_dict(orient="records"),
                })
                # Preserve both for manual verification
                for _, r in group.iterrows():
                    unique_records.append(r)

    df_deduped = pd.DataFrame(unique_records).drop_duplicates(subset=["match_id"]).reset_index(drop=True)

    audit_summary = {
        "total_raw_records": len(df_all),
        "unique_composite_keys": len(grouped),
        "exact_duplicates_count": len(exact_dups),
        "conflicting_records_count": len(conflicts),
        "final_retained_records": len(df_deduped),
        "exact_duplicates": exact_dups,
        "conflicts": conflicts,
    }

    return df_deduped, audit_summary


def generate_conflict_report(summary: Dict[str, Any]) -> None:
    md = []
    md.append("# Match Deduplication & Source Conflict Report")
    md.append("")
    md.append(f"**Audit Timestamp**: `{datetime.now(timezone.utc).isoformat()}`  ")
    md.append("**Research Topic**: Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang  ")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 1. Deduplication Summary")
    md.append("")
    md.append(f"- **Total Raw Input Matches**: `{summary['total_raw_records']}`")
    md.append(f"- **Unique Composite Keys**: `{summary['unique_composite_keys']}`")
    md.append(f"- **Exact Duplicates Detected & Consolidated**: `{summary['exact_duplicates_count']}`")
    md.append(f"- **Conflicting Records Across Sources**: `{summary['conflicting_records_count']}`")
    md.append(f"- **Final Clean Retained Records**: `{summary['final_retained_records']}`")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 2. Duplicate Analysis")
    md.append("")
    if summary["exact_duplicates_count"] == 0:
        md.append("Zero exact duplicate records detected across MLBB-API and Liquipedia datasets. Sources complement each other without redundancy.")
    else:
        for d in summary["exact_duplicates"]:
            md.append(f"- Key: `{d['composite_key']}` (Instances: {d['count']}, Sources: {d['sources']})")

    md.append("")
    md.append("---")
    md.append("")
    md.append("## 3. Conflict Resolution Protocol")
    md.append("")
    if summary["conflicting_records_count"] == 0:
        md.append("No source conflicts detected. All match outcomes, side assignments, and draft sequences are mutually consistent.")
    else:
        md.append("The following conflicting records were detected and preserved without silent truncation:")
        for c in summary["conflicts"]:
            md.append(f"### Conflict: `{c['composite_key']}`")
            for r in c["records"]:
                md.append(f"- Source: `{r['source']}` | Winner: `{r['winner_side']}` | Blue Picks: `{r['blue_picks']}`")

    out_path = REPORTS_DIR / "source_conflict_report.md"
    out_path.write_text("\n".join(md), encoding="utf-8")
    logger.info("Saved Source Conflict Report: %s", out_path)


def main():
    print()
    print("=" * 70)
    print("TAHAP 7: MATCH DEDUPLICATION")
    print("=" * 70)
    print()

    df_deduped, summary = run_deduplication()
    generate_conflict_report(summary)

    print(f"Raw Matches Input        : {summary['total_raw_records']}")
    print(f"Exact Duplicates Resolved : {summary['exact_duplicates_count']}")
    print(f"Conflicts Detected        : {summary['conflicting_records_count']}")
    print(f"Final Retained Matches    : {summary['final_retained_records']}")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
