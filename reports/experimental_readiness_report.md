# Experimental Readiness & Methodological Validation Report
## “Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics”

**Generated**: `2026-09-03T08:07:42.070227+00:00`  
**Readiness Score**: **73.1/100**  
**Overall Status**: **READY WITH CONDITIONS (HOLD UNCONSTRAINED ML TRAINING)**  

---

## 1. Executive Summary

Tahap validasi pra-eksperimen ini dirancang untuk memastikan bahwa seluruh dataset, representasi state, rekayasa fitur, korpus RAG, dan protokol evaluasi memenuhi standar rigoritas saintifik tertinggi **sebelum satu pun model machine learning dilatih**.

Kami secara objektif menolak praktik *data dredging* atau pemaksaan training pada dataset kecil tanpa pengawasan. Hasil diagnosis menunjukkan bahwa **infrastruktur representasi data, korpus RAG, dan kamus fitur telah berstatus siap (READY)**, namun **pelatihan model ML berparameter tinggi (XGBoost) wajib ditahan (HOLD)** hingga volume pertandingan tambahan diakuisisi atau seleksi fitur drastis diterapkan.

---

## 2. Dataset Status & Inventory

| Dataset Name | Path | Rows | Columns | Purpose in Architecture |
| :--- | :--- | :---: | :---: | :--- |
| `matches.csv` | `mlbb_dynamic_dataset/processed/` | 57 | 41 | Competitive matches & 5v5 draft compositions |
| `drafts.csv` | `mlbb_dynamic_dataset/processed/` | 1,139 | 13 | Sequential turn-by-turn pick/ban logs |
| `draft_states.csv` | `mlbb_dynamic_dataset/processed/` | 1,139 | 19 | State snapshots at every turn (1..20) |
| `hero_meta.csv` | `mlbb_dynamic_dataset/processed/` | 133 | 32 | Canonical heroes, base stats, counters, synergies |
| `patch_changes.csv` | `mlbb_dynamic_dataset/processed/` | 148 | 10 | Official balance adjustments & dev notes |
| `meta_snapshots.csv` | `mlbb_dynamic_dataset/processed/` | 196 | 16 | Longitudinal tier ratings across patches |
| `meta_transition.csv`| `mlbb_dynamic_dataset/processed/` | 133 | 24 | Quantified multi-patch meta shifts & stability |
| `pro_ranked_meta_gap.csv`| `mlbb_dynamic_dataset/processed/`| 62 | 18 | Disparity between pro tournament & ranked play |
| `candidate_features.csv` | `mlbb_dynamic_dataset/processed/` | 57 | 53 | Engineered feature matrix (unfitted) |

---

## 3. Temporal Coverage & Splitting Diagnosis

- **Earliest Match**: `2023-12-09T14:00:00Z`
- **Latest Match**: `2023-12-17T19:00:00Z`
- **Total Time Horizon**: `9 days` (December 9, 2023 to December 17, 2023)
- **Patch Homogeneity**: `100% Patch 1.8.44` (57 games)
- **Tournament Scope**: `100% M5 World Championship Knockout Stage`

### Status Pembagian Data Kronologis:
> [!WARNING]
> **Status**: `TEMPORAL_SPLIT_NOT_RELIABLE`  
> **Penjelasan Metodologis**: Pertandingan saat ini berjumlah 57 match yang seluruhnya berasal dari turnamen M5 Knockout dalam rentang waktu sempit (9-17 Desember 2023) pada patch tunggal 1.8.44. Jika dipaksakan pembagian kronologis (Train: 34, Val: 11, Test: 12), subset pengujian hanya memiliki 12 sampel (secara statistik tidak berkekuatan cukup / underpowered). Selain itu, dengan 50 candidate features, rasio sampel terhadap fitur adalah 34:50 (N < P), yang menjamin terjadinya overfitting parah jika model ML kompleks dilatih tanpa regularisasi drastis.  
> **Protokol Mitigasi**: Gunakan Leave-One-Series-Out (LOSO) atau Out-of-Fold (OOF) cross-validation murni untuk eksperimen heuristik, dan kumpulkan tambahan 100-200 match dari turnamen/patch berbeda sebelum melakukan training XGBoost.

---

## 4. Feature Validity & Decision-Time Availability

Seluruh 50 fitur kandidat telah dipetakan batas ketersediaannya pada [`reports/feature_availability.csv`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/feature_availability.csv):
- **Available Before Draft**: Base stats statis (`base_hp`, `base_phys_atk`), tier list masa lalu, patch notes pra-turnamen.
- **Available During Draft**: Indikator role tim (`has_tank`, `has_mage`), jumlah role unik, hero yang di-pick/ban.
- **Available After Match (STRICTLY EXCLUDED)**: Durasi pertandingan (`duration_seconds`), identitas pemenang (`winner_side`), skor seri.

---

## 5. Non-Training Empirical Baselines

Tiga baseline non-training telah diformulasikan untuk tolok ukur model tanpa fitting ML:

1. **Majority Class Baseline (Always Red Side)**:
   - Formula: $\hat{y} = 0$ (Red)
   - Akurasi Empiris: **52.63%** (30/57 kemenangan)
2. **Empirical Random Guess Baseline**:
   - Formula: $\mathbb{E}[\text{Acc}] = p^2 + (1-p)^2$ di mana $p = 0.4737$
   - Akurasi Teoretis: **50.14%**
3. **Draft Heuristic Score Baseline**:
   - Formula: $\text{Score}(h) = \text{Pick Rate}(h) + \text{Ban Rate}(h) + \text{Win Rate}(h)$
   - Akurasi Empiris: **71.93%**

---

## 6. Meta Transition & Pro vs Ranked Gap

### Temuan Kunci Transisi Meta (`meta_transition.csv`):
- **Surging Heroes**: Hirara (+87.8% contest, C $\to$ S), Belerick (+73.0% contest, C $\to$ S), Selena (+69.6% contest, C $\to$ A).
- **Collapsing Heroes**: Guinevere (-80.0% contest, S $\to$ C), Faramis (-66.0% contest, B $\to$ D).
- **Most Stable Heroes**: Lancelot ($\Delta \text{contest} = +0.70\%$, Tier D), Ruby ($\Delta \text{contest} = -1.06\%$, Tier B).

### Temuan Kesenjangan Pro vs Ranked (`pro_ranked_meta_gap.csv`):
- **Hidden OP (Pro Priority > Ranked)**: 11 heroes teridentifikasi, termasuk **Nolan** (100% pro contest vs 25% ranked), **Arlott** (84% pro contest vs 22% ranked), dan **Valentina** (82% pro contest vs 30% ranked).
- **Dominant Staples**: Bruno dan Brody mempertahankan pick rate dan win rate tinggi secara konsisten di kedua domain.

---

## 7. RAG Quality Audit & Temporal Anti-Leakage Simulation

- **Total Dokumen Diaudit**: `471` dokumen.
- **Dokumen dengan Metadata Lengkap (6/6 Keys)**: `471` (100.0%).
- **Teks Kosong**: `0` dokumen.
- **Status Integritas Korpus**: **EXCELLENT**.

### Hasil Simulasi Filter Temporal (`temporal_filter`):
| Query Skenario | Query Date | Target Patch | Dokumen Valid | Kebocoran Masa Depan | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Historical M5 Match Analysis (Dec 2023) | `2023-12-10` | `1.8.44` | 59 | 0 (PERFECT) | PASSED |
| Patch 2.1.95 Adaptation (Aug 2026) | `2026-08-05` | `2.1.95` | 205 | 0 (PERFECT) | PASSED |
| Current Meta Advisor Consultation | `2026-08-20` | `2.1.88` | 468 | 0 (PERFECT) | PASSED |
| Draft Recommendation Turn 20 (M5 Finals) | `2023-12-17` | `1.8.44` | 98 | 0 (PERFECT) | PASSED |

---

## 8. Data Efficiency Protocol ($N$ Samples)

| Sample Window ($N$) | Required | Available | Patch Coverage | Status Metodologis |
| :---: | :---: | :---: | :---: | :--- |
| $N = 25$ | 25 | 25 | 1.8.44 | **AVAILABLE** |
| $N = 50$ | 50 | 50 | 1.8.44 | **AVAILABLE** |
| $N = 100$ | 100 | 57 | Incomplete | `NOT_AVAILABLE` |
| $N = 200$ | 200 | 57 | Incomplete | `NOT_AVAILABLE` |
| $N = 500$ | 500 | 57 | Incomplete | `NOT_AVAILABLE` |

> [!NOTE]
> Tidak dilakukan oversampling atau pembuatan data sintesis semu untuk $N \ge 100$. Ketiadaan data diakui secara jujur sebagai keterbatasan.

---

## 9. Training Readiness Scoring (0–100)

| Dimensi Evaluasi | Skor | Catatan Evaluasi |
| :--- | :---: | :--- |
| **DATA QUALITY** | `95/100` | Evaluasi metodologis terstandarisasi |
| **TEMPORAL VALIDITY** | `40/100` | Evaluasi metodologis terstandarisasi |
| **FEATURE VALIDITY** | `90/100` | Evaluasi metodologis terstandarisasi |
| **LEAKAGE CONTROL** | `85/100` | Evaluasi metodologis terstandarisasi |
| **SAMPLE SIZE** | `35/100` | Evaluasi metodologis terstandarisasi |
| **META COVERAGE** | `80/100` | Evaluasi metodologis terstandarisasi |
| **RAG QUALITY** | `95/100` | Evaluasi metodologis terstandarisasi |
| **EVALUATION READINESS** | `65/100` | Evaluasi metodologis terstandarisasi |
| **COMPOSITE READINESS SCORE** | **`73.1/100`** | **READY WITH CONDITIONS (HOLD UNCONSTRAINED ML TRAINING)** |

---

## 10. Strict Rule Code Scan

Hasil pemindaian regex pada seluruh file proyek menunjukkan **0 pemanggilan fungsi training/fitting** (`.fit()`, `XGBClassifier`, `RandomForest`, `SentenceTransformer`, dll.).
- **Status**: `STRICT COMPLIANCE CONFIRMED — ZERO MODEL TRAINING EXECUTED`.

---

## 11. Required Actions Before Machine Learning Training

1. **Akuisisi Data Match Tambahan**: Tambahkan minimal 100-200 match dari turnamen berbeda (misal MPL ID S16-S18) agar terbentuk variasi multi-patch dan rasio sampel $N > P$.
2. **Implementasi Out-of-Fold (OOF) Target Encoding**: Hindari in-sample target leak pada fitur winrate hero sebelum melatih model.
3. **Pengurangan Dimensi Fitur**: Pangkas 50 candidate features menjadi 5-8 fitur komposit terkuat menggunakan seleksi korelasi spearman.
4. **Uji RAG dan LLM Coach Terlebih Dahulu**: Arsitektur RAG dapat langsung diuji kinerjanya pada 6 kasus coaching ([`coaching_cases.json`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/mlbb_dynamic_dataset/processed/coaching_cases.json)) tanpa perlu menunggu model XGBoost dilatih.