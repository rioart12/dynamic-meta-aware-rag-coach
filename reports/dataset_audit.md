# MLBB Dynamic Dataset Audit Report

**Audit Timestamp**: `2026-09-03T07:32:50.764874+00:00`  
**Overall Integrity Status**: **PASSED**  

---

## 1. Dataset Dimensions & Memory Footprint

| Dataset Name | Rows | Columns | Memory (KB) | Duplicate Rows | Null Values | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `matches.csv` | 57 | 41 | 151.86 | 0 | 0 | OK |
| `drafts.csv` | 1,139 | 13 | 776.36 | 0 | 0 | OK |
| `hero_meta.csv` | 133 | 32 | 113.36 | 0 | 985 | OK |
| `patch_changes.csv` | 148 | 10 | 106.8 | 0 | 11 | OK |
| `meta_snapshots.csv` | 196 | 16 | 163.35 | 0 | 601 | OK |

---

## 2. Target Variable Distribution (`is_blue_win`)

- **Total Match Observations**: `57`
- **Blue Side Wins**: `27` (47.37%)
- **Red Side Wins**: `30` (52.63%)
- **Classification Balance Assessment**: `WELL_BALANCED`

> [!NOTE]
> Distribusi target biner seimbang (47.4% Blue vs 52.6% Red), menunjukkan bahwa map side advantage pada turnamen M5 tidak mengalami skew ekstrem, menjadikannya target yang valid untuk evaluasi model klasifikasi.

---

## 3. Cross-Dataset Consistency Analysis

- **Canonical Heroes in Feature Store (`hero_meta.csv`)**: `133`
- **Distinct Heroes in Pro Drafts (`drafts.csv`)**: `62`
- **Draft Unmatched Hero Names**: `[]` (Must be 0 for perfect mapping)
- **Match Picks/Bans Unmatched Names**: `[]`
- **Snapshot Unmatched Hero Names**: `[]`

- **Match ID Alignment Between `matches.csv` and `drafts.csv`**: `57 matches` vs `57 drafts` — **Perfect Alignment**: `True`

### Observed Patch Versions Across Sources
- **`matches.csv`**: ['1.8.44']
- **`drafts.csv`**: ['1.8.44']
- **`patch_changes.csv`**: ['patch-1.8.30', 'patch-1.8.44', 'patch-2.1.95']
- **`meta_snapshots.csv`**: ['1.8.44', '2.1.88', '2.1.95']

---

## 4. Anomaly Detection & Quality Checks

No critical anomalies or data violations detected across all numeric and logical constraints.
- No negative or zero Base HP values.
- No win rates outside [0.0, 1.0].
- No draft turn orders outside 1..20.
- No match durations under 5 minutes.

---

## 5. Column-Level Profiling Summary

### `matches.csv` (57 rows, 41 cols)

| Column Name | Dtype | Null Count | Null % | Unique Values | Sample Categories |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `match_id` | `object` | 0 | 0.0% | 57 | - |
| `series_id` | `object` | 0 | 0.0% | 14 | - |
| `series_format` | `object` | 0 | 0.0% | 2 | BO5, BO7 |
| `series_score` | `object` | 0 | 0.0% | 6 | 1-3, 3-2, 3-1, 0-3 |
| `tournament_id` | `object` | 0 | 0.0% | 1 | m5-world-championship |
| `tournament_name` | `object` | 0 | 0.0% | 1 | M5 World Championship |
| `stage` | `object` | 0 | 0.0% | 1 | Knockout Stage |
| `game_number` | `int64` | 0 | 0.0% | 7 | - |
| `date` | `object` | 0 | 0.0% | 14 | - |
| `date_iso` | `object` | 0 | 0.0% | 14 | - |
| `patch_version` | `object` | 0 | 0.0% | 1 | 1.8.44 |
| `duration_seconds` | `int64` | 0 | 0.0% | 56 | - |
| `duration_str` | `object` | 0 | 0.0% | 56 | - |
| `blue_team_id` | `object` | 0 | 0.0% | 10 | team-fire-flux-esports, team-devu, team-blck, team-ap.bren |
| `blue_team_name` | `object` | 0 | 0.0% | 10 | Fire Flux Esports, Devu, Blck, Ap.Bren |
| `red_team_id` | `object` | 0 | 0.0% | 9 | team-devu, team-fire-flux-esports, team-onic, team-see-you-soon |
| `red_team_name` | `object` | 0 | 0.0% | 9 | Devu, Fire Flux Esports, Onic, See You Soon |
| `winner_team_id` | `object` | 0 | 0.0% | 10 | team-devu, team-fire-flux-esports, team-blck, team-onic |
| `winner_team_name` | `object` | 0 | 0.0% | 10 | Devu, Fire Flux Esports, Blck, Onic |
| `winner_side` | `object` | 0 | 0.0% | 2 | red, blue |
| `is_blue_win` | `int64` | 0 | 0.0% | 2 | - |
| `blue_pick_1` | `object` | 0 | 0.0% | 14 | - |
| `blue_pick_2` | `object` | 0 | 0.0% | 13 | - |
| `blue_pick_3` | `object` | 0 | 0.0% | 9 | Lylia, Faramis, Novaria, Valentina |
| `blue_pick_4` | `object` | 0 | 0.0% | 9 | Beatrix, Bruno, Irithel, Claude |
| `blue_pick_5` | `object` | 0 | 0.0% | 15 | - |
| `red_pick_1` | `object` | 0 | 0.0% | 11 | - |
| `red_pick_2` | `object` | 0 | 0.0% | 13 | - |
| `red_pick_3` | `object` | 0 | 0.0% | 11 | - |
| `red_pick_4` | `object` | 0 | 0.0% | 9 | Brody, Bruno, Irithel, Beatrix |
| `red_pick_5` | `object` | 0 | 0.0% | 18 | - |
| `blue_picks` | `object` | 0 | 0.0% | 56 | - |
| `red_picks` | `object` | 0 | 0.0% | 57 | - |
| `blue_picks_ids` | `object` | 0 | 0.0% | 56 | - |
| `red_picks_ids` | `object` | 0 | 0.0% | 57 | - |
| `blue_bans` | `object` | 0 | 0.0% | 56 | - |
| `red_bans` | `object` | 0 | 0.0% | 55 | - |
| `blue_bans_ids` | `object` | 0 | 0.0% | 56 | - |
| `red_bans_ids` | `object` | 0 | 0.0% | 55 | - |
| `draft_complete` | `bool` | 0 | 0.0% | 1 | - |
| `vod_url` | `object` | 0 | 0.0% | 57 | - |

### `drafts.csv` (1139 rows, 13 cols)

| Column Name | Dtype | Null Count | Null % | Unique Values | Sample Categories |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `match_id` | `object` | 0 | 0.0% | 57 | - |
| `action_order` | `int64` | 0 | 0.0% | 20 | - |
| `phase` | `int64` | 0 | 0.0% | 2 | - |
| `action_type` | `object` | 0 | 0.0% | 2 | ban, pick |
| `team_side` | `object` | 0 | 0.0% | 2 | blue, red |
| `team_id` | `object` | 0 | 0.0% | 10 | team-fire-flux-esports, team-devu, team-onic, team-blck |
| `team_name` | `object` | 0 | 0.0% | 10 | Fire Flux Esports, Devu, Onic, Blck |
| `hero_id` | `object` | 0 | 0.0% | 62 | - |
| `hero_name` | `object` | 0 | 0.0% | 62 | - |
| `hero_role` | `object` | 0 | 0.0% | 16 | - |
| `is_team_winner` | `int64` | 0 | 0.0% | 2 | - |
| `patch_version` | `object` | 0 | 0.0% | 1 | 1.8.44 |
| `tournament_name` | `object` | 0 | 0.0% | 1 | M5 World Championship |

### `hero_meta.csv` (133 rows, 32 cols)

| Column Name | Dtype | Null Count | Null % | Unique Values | Sample Categories |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `hero_id` | `object` | 0 | 0.0% | 133 | - |
| `hero_name` | `object` | 0 | 0.0% | 133 | - |
| `role_primary` | `object` | 0 | 0.0% | 6 | Assassin, Tank, Fighter, Support |
| `role_secondary` | `object` | 97 | 72.93% | 5 | Mage, Assassin, Fighter, Support |
| `lane_primary` | `object` | 20 | 15.04% | 4 | Jungle, Roam, Mid, Gold |
| `specialties` | `object` | 0 | 0.0% | 64 | - |
| `damage_type` | `object` | 0 | 0.0% | 2 | magic, physical |
| `resource_type` | `object` | 0 | 0.0% | 3 | mana, none, energy |
| `base_hp` | `int64` | 0 | 0.0% | 94 | - |
| `hp_growth` | `float64` | 0 | 0.0% | 92 | - |
| `base_mana` | `int64` | 0 | 0.0% | 4 | - |
| `mana_growth` | `int64` | 0 | 0.0% | 3 | - |
| `base_physical_attack` | `int64` | 0 | 0.0% | 34 | - |
| `physical_attack_growth` | `float64` | 0 | 0.0% | 58 | - |
| `base_magic_power` | `int64` | 0 | 0.0% | 1 | - |
| `base_physical_defense` | `int64` | 0 | 0.0% | 17 | - |
| `base_magic_defense` | `int64` | 0 | 0.0% | 3 | - |
| `base_attack_speed` | `float64` | 0 | 0.0% | 27 | - |
| `base_movement_speed` | `int64` | 0 | 0.0% | 14 | - |
| `skills_count` | `int64` | 0 | 0.0% | 2 | - |
| `meta_tier_current` | `object` | 0 | 0.0% | 5 | C, D, B, S |
| `pro_contest_rate` | `float64` | 71 | 53.38% | 34 | - |
| `pro_pick_rate` | `float64` | 71 | 53.38% | 21 | - |
| `pro_ban_rate` | `float64` | 71 | 53.38% | 22 | - |
| `pro_win_rate` | `float64` | 71 | 53.38% | 27 | - |
| `pro_category` | `object` | 71 | 53.38% | 3 | LOW_CONTEST, MEDIUM_CONTEST, HIGH_CONTEST |
| `pro_sample_size` | `int64` | 0 | 0.0% | 22 | - |
| `advisor_win_rate` | `float64` | 116 | 87.22% | 17 | - |
| `advisor_pick_rate` | `float64` | 116 | 87.22% | 17 | - |
| `advisor_ban_rate` | `float64` | 116 | 87.22% | 15 | - |
| `top_counters` | `object` | 81 | 60.9% | 47 | - |
| `top_synergies` | `object` | 84 | 63.16% | 47 | - |

### `patch_changes.csv` (148 rows, 10 cols)

| Column Name | Dtype | Null Count | Null % | Unique Values | Sample Categories |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `patch_id` | `object` | 0 | 0.0% | 3 | patch-1.8.30, patch-1.8.44, patch-2.1.95 |
| `patch_version` | `object` | 0 | 0.0% | 3 | 1.8.30, 1.8.44, 2.1.95 |
| `release_date` | `object` | 0 | 0.0% | 3 | 2023-11-07, 2023-12-20, 2026-08-04 |
| `season` | `int64` | 0 | 0.0% | 2 | - |
| `target_type` | `object` | 0 | 0.0% | 2 | hero, equipment |
| `target_id` | `object` | 0 | 0.0% | 121 | - |
| `target_name` | `object` | 0 | 0.0% | 121 | - |
| `change_type` | `object` | 0 | 0.0% | 4 | adjustment, nerf, revamp, buff |
| `summary` | `object` | 11 | 7.43% | 137 | - |
| `details` | `object` | 0 | 0.0% | 48 | - |

### `meta_snapshots.csv` (196 rows, 16 cols)

| Column Name | Dtype | Null Count | Null % | Unique Values | Sample Categories |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `snapshot_id` | `object` | 0 | 0.0% | 196 | - |
| `source` | `object` | 0 | 0.0% | 3 | mlbb_api_pro_analytics, mlbb_meta_advisor, mlbb_lab_reports |
| `patch_version` | `object` | 0 | 0.0% | 3 | 1.8.44, 2.1.88, 2.1.95 |
| `snapshot_date` | `object` | 0 | 0.0% | 3 | 2023-12-17, 2026-08-20, 2026-09-02 |
| `hero_name` | `object` | 0 | 0.0% | 134 | - |
| `hero_id` | `object` | 0 | 0.0% | 134 | - |
| `role` | `object` | 0 | 0.0% | 26 | - |
| `lane` | `object` | 0 | 0.0% | 16 | - |
| `tier_grade` | `object` | 0 | 0.0% | 7 | B, S, D, C |
| `win_rate` | `float64` | 117 | 59.69% | 44 | - |
| `pick_rate` | `float64` | 117 | 59.69% | 38 | - |
| `ban_rate` | `float64` | 117 | 59.69% | 37 | - |
| `contest_rate` | `float64` | 117 | 59.69% | 51 | - |
| `sample_size` | `float64` | 133 | 67.86% | 22 | - |
| `category` | `object` | 0 | 0.0% | 9 | HIGH_CONTEST, MEDIUM_CONTEST, LOW_CONTEST, God Tier. First pick or perma-ban. |
| `key_insights` | `object` | 0 | 0.0% | 68 | - |
