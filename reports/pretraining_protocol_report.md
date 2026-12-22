# Pre-Training Experimental Protocol & Governance Final Report
## “Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics”

**Report Status**: **FORMALLY APPROVED & LOCKED**  
**Pre-Training Gate**: **`PRETRAINING_GATE = PASSED`**  
**Governing Rule**: **STRICT ZERO-MODEL-TRAINING COMPLIANCE** (No machine learning training or LLM inference executed).

---

## 1. Executive Summary

Laporan ini mengunci seluruh protokol eksperimen, batas keputusan, arsitektur validasi temporal, pembagian fold, matriks kebocoran data, seleksi fitur non-parametrik, baseline expanding window, serta kontrak metrik sebelum satu pun model machine learning (XGBoost) atau inferensi Large Language Model (LLM) diizinkan berjalan.

Dengan ekspansi dataset menjadi **286 pertandingan kompetitif tingkat profesional** lintas **6 versi patch keseimbangan** (`1.7.44`, `1.8.20`, `1.8.44`, `1.8.84`, `1.9.20`, `1.9.32`) dan **6 turnamen resmi** (M4, M5, M6, MPL ID S12, S13, S14), kendala keterbatasan sampel sebelumnya ($N=57$, single patch) telah teratasi sepenuhnya. Dataset kini memiliki kekuatan statistik yang cukup untuk evaluasi generalisasi lintas patch tanpa risiko *look-ahead leakage*.

---

## 2. Dataset Version

- **Immutable Dataset Identifier**: **`EXP-BASE-v1.0`**
- **Manifest File**: [`reports/dataset_manifest.json`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/dataset_manifest.json)
- **Cakupan Entitas**:
  - `matches_extended.csv`: 286 match, 39 kolom (`sha256:c9b3ae848884b0433...`)
  - `drafts_extended.csv`: 5,719 aksi pick/ban, 10 kolom (`sha256:0395616f26317fb0e...`)
  - `ranked_meta_extended.csv`: 134 catatan meta ranked publik (`sha256:092f633b1f2fe497e...`)
  - `candidate_features.csv`: 286 match $\times$ 53 fitur (`sha256:79e1efc4afcd9b4dc...`)
  - `hero_meta.csv`: 133 hero kanonikal (`sha256:b462b49c7978cb539...`)
  - `patch_changes.csv`: 148 catatan buff/nerf/revamp (`sha256:6f3771be3fb1f4c19...`)

---

## 3. Target Definition

Target klasifikasi biner supervised didefinisikan secara tidak dapat diubah:
$$\mathbf{y} = \text{is\_blue\_win} \in \{0, 1\}$$
- Kelas 1 (Blue Win): 136 match (**47.55%**)
- Kelas 0 (Red Win): 150 match (**52.45%**)
- **Baseline Mayoritas Global**: **52.45%**.

---

## 4. Decision-Time Boundary

Tersedia dalam [`reports/decision_time_feature_matrix.csv`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/decision_time_feature_matrix.csv):
1. **Decision Point 1 (Pre-Draft & During-Draft)**: Fitur statistik masa lalu ($t_{\text{stat}} < t_{\text{match}}$), base stats statis, dan hero yang telah terkunci hingga turn $k$.
2. **Decision Point 2 (Post-Draft / Pre-Match)**: Komposisi lengkap 5v5 (turn 20 selesai), role flags, total base stats differentials, dan counter matrix pre-match.
3. **Post-Match Boundary (STRICTLY FORBIDDEN)**: Durasi pertandingan, KDA pemain, gol pembeda in-game, dan nama pemenang.

---

## 5. Leakage Control

Berdasarkan audit [`reports/final_leakage_matrix.csv`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/final_leakage_matrix.csv):
- **SAFE (32 fitur)**: Base attributes, role indicators, patch notes resmi. Bebas kebocoran.
- **CONDITIONAL (17 fitur)**: Hero win rate dan contest rate. **Wajib** dihitung menggunakan expanding historical window ($t < t_{\text{match}}$) atau Out-of-Fold (OOF) target encoding.
- **FORBIDDEN (9 variabel)**: Durasi, skor seri, nama pemenang, telemetri in-game (turret, lord kills).

---

## 6. Temporal Validation (Protocol A & Protocol B)

Terdokumentasi pada [`mlbb_dynamic_dataset/processed/temporal_split_manifest.csv`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/mlbb_dynamic_dataset/processed/temporal_split_manifest.csv):
- **Protocol A (Forward Patch Expanding Window)**:
  - FOLD-A1: Train `1.7.44` (75) $\to$ Val `1.8.20` (36) $\to$ Test `1.8.44` (57)
  - FOLD-A2: Train `1.7.44;1.8.20` (111) $\to$ Val `1.8.44` (57) $\to$ Test `1.8.84` (34)
  - FOLD-A3: Train `1.7.44..1.8.44` (168) $\to$ Val `1.8.84` (34) $\to$ Test `1.9.20` (35)
  - FOLD-A4: Train `1.7.44..1.8.84` (202) $\to$ Val `1.9.20` (35) $\to$ Test `1.9.32` (49)
- **Protocol B (Within-Patch Holdout)**: Partisi 70% Dev / 15% Val / 15% Test valid untuk patch $N \ge 40$ (`1.7.44`, `1.8.44`, `1.9.32`), sedangkan patch dengan $N < 40$ ditandai `NOT_RELIABLE`.

---

## 7. Patch Holdout Generalization

Terdokumentasi pada [`reports/patch_holdout_plan.csv`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/patch_holdout_plan.csv):
- Menguji kemampuan model mentransfer pemahaman meta ke patch yang belum pernah dilihat (*unseen patch*):
  - `EXP-HOLDOUT-M5`: Test pada Patch 1.8.44 (57 matches)
  - `EXP-HOLDOUT-S13`: Test pada Patch 1.8.84 (34 matches)
  - `EXP-HOLDOUT-S14`: Test pada Patch 1.9.20 (35 matches)
  - `EXP-HOLDOUT-M6`: Test pada Patch 1.9.32 (49 matches)
- Aturan arah temporal: $t_{\text{test}} > t_{\text{train}}$ secara mutlak.

---

## 8. Feature Sets

Terdokumentasi pada [`reports/feature_sets.json`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/feature_sets.json):
1. **SET A (Minimal Defensible Core, 12 fitur)**:
   `diff_total_base_hp`, `diff_total_phys_atk`, `diff_distinct_role_count`, `diff_tier_s_a_count`, `diff_avg_pro_wr`, `diff_avg_pro_contest_rate`, `diff_buffed_count`, `diff_nerfed_count`, `blue_counter_hits`, `red_counter_hits`, `diff_counter_hits`, `diff_meta_strength`.
2. **SET B (Moderate Structural, 20 fitur)**:
   SET A + 8 role composition indicators (`has_tank`, `has_mage`, `has_marksman`, `has_fighter`).
3. **SET C (Full-Safe Comprehensive, 43 fitur)**:
   Seluruh fitur non-constant yang lolos audit kebocoran data.

---

## 9. Baseline Protocol

Terdokumentasi pada [`reports/baseline_protocol.md`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/baseline_protocol.md):
- **Majority Class Expanding Window**: **53.50%**
- **Empirical Random Guess**: **50.57%**
- **Expanding Window Draft Heuristic**: **50.00%** (Post burn-in).
- *Kesimpulan*: Baseline heuristik tanpa pembobotan ML setara dengan peluang acak (~50%). Model ML (XGBoost) wajib melampaui ambang batas ini secara signifikan ($\ge 60\%$) agar dinilai memiliki nilai tambah prediktif.

---

## 10. Dynamic Meta Protocol

Terdokumentasi pada [`mlbb_dynamic_dataset/processed/match_meta_alignment.csv`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/mlbb_dynamic_dataset/processed/match_meta_alignment.csv):
- Setiap match berpasangan dengan snapshot meta terakhir yang rilis sebelum pertandingan:
  $$\text{meta\_snapshot\_date} \le \text{match\_date}$$
- Nol kebocoran meta masa depan terdeteksi pada 286 match.

---

## 11. RAG Evaluation Protocol

Terdokumentasi pada [`mlbb_dynamic_dataset/processed/rag_evaluation_cases.csv`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/mlbb_dynamic_dataset/processed/rag_evaluation_cases.csv):
- 6 skenario kueri benchmark: *Draft Recommendation, Counter Pick, Lane Matchup, Team Composition, Patch Adaptation, Meta Explanation*.
- Filter temporal: `document_date <= query_date`. Target kebocoran dokumen masa depan: **$0.00\%$**.

---

## 12. Human Coaching Evaluation Protocol

Terdokumentasi pada [`reports/human_evaluation_protocol.md`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/human_evaluation_protocol.md):
- Penilaian double-blind oleh 3 panelis ahli esports berlisensi pada skala Likert 1–5.
- 5 Dimensi: *Correctness, Evidence Grounding, Tactical Actionability, Explanation Quality, Patch Relevance*.
- Target konsensus: Fleiss' Kappa $\kappa \ge 0.70$, Composite Score $\ge 4.0 / 5.0$.

---

## 13. Data Efficiency Protocol

Terdokumentasi pada [`reports/data_efficiency_protocol.md`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/data_efficiency_protocol.md):
- Jendela pengamatan: $N \in [25, 50, 100, 150, 200]$.
- Evaluasi kecepatan rekonstruksi meta: Top-15 Overlap dan Spearman Rank Correlation ($\rho$).

---

## 14. Metrics Contract

Terdokumentasi pada [`reports/metrics_contract.md`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/metrics_contract.md):
- Prediksi: Accuracy, F1-Score, ROC-AUC, Brier Score, Log Loss, ECE.
- Meta: Spearman $\rho$, Kendall $\tau$, Top-K Overlap.
- RAG: Precision@3, Recall@5, MRR, Temporal Leakage Rate.

---

## 15. Reproducibility Contract

Terdokumentasi pada [`reports/reproducibility_contract.md`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/reproducibility_contract.md):
- Standard Seed: `42`.
- Environment: Python 3.10.1, pandas 2.2.2, numpy 1.26.4, scikit-learn 1.4.2, scipy 1.13.0.
- Checksum integritas kriptografis terkunci pada `reports/dataset_manifest.json`.

---

## 16. Pre-Training Gate Status

Eksekusi `scripts/33_pretraining_gate.py` mengonfirmasi:
- `DATA_LOCKED`: **PASSED**
- `TEMPORAL_PROTOCOL_LOCKED`: **PASSED**
- `LEAKAGE_PROTOCOL_LOCKED`: **PASSED**
- `FEATURE_PROTOCOL_LOCKED`: **PASSED**
- `RAG_PROTOCOL_LOCKED`: **PASSED**
- `EVALUATION_PROTOCOL_LOCKED`: **PASSED**
- **PRETRAINING_GATE**: **`PASSED`**

---

## 17. Remaining Scientific Risks & Mitigations

1. **High-Rank Solo Queue Gap**:
   Data match berasal dari ranah tim profesional (5-man stack). Evaluasi pada solo ranked publik perlu menggunakan penyesuaian bobot fleksibilitas hero.
2. **Hero Pool Niche Under-Sampling**:
   Dari 133 hero, 106 hero teramati dalam draft kompetitif. 27 hero yang belum pernah di-pick/ban dalam turnamen tier-1 membutuhkan prior statis berbasis build analyser.
3. **Zero In-Game Telemetry Dependence**:
   Model dirancang murni memprediksi dari fase draft (pre-match). Kemenangan in-game tetap dipengaruhi eksekusi mekanik pemain di lapangan (misal blunder perebutan Lord di late-game).
