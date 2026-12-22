# Research Experimentation & Evaluation Plan
## “Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics”

**Author / Role**: Machine Learning & Data Science Engineering Team  
**Date**: September 2026  
**Status**: Experimental Design Approved (No Model Fitting Executed in this Phase)  

---

## 1. Executive Research Architecture

Penelitian ini bertujuan untuk mengatasi kelemahan mendasar model AI konvensional dalam esports: **ketidakmampuan beradaptasi terhadap perubahan meta permainan (*meta drift*) pasca-rilis patch balance baru**. 

Sistem yang diajukan menggabungkan tiga pilar utama:
1. **Dynamic Meta-Aware Analytics Engine**: Model tabular (XGBoost) yang dilatih pada fitur komposisi draft dan *recent match evidence* untuk memprediksi probabilitas kemenangan draft serta menghitung nilai kontribusi marginal hero.
2. **Explainable Gameplay Analytics (SHAP)**: Menghasilkan nilai *SHAP attribution* per fitur (misal keunggulan counter, durabilitas tim, sinergi) untuk mengubah prediksi angka probabilitas menjadi penjelasan rasional.
3. **Patch-Aware Dynamic RAG**: Sistem temu balik informasi yang mengontekstualisasikan saran taktis menggunakan dokumen patch notes resmi, profil hero, data head-to-head empiris, dan tren meta terkini.

```
                  +--------------------------------------------------+
                  |               Input: Current Draft               |
                  |     (Turn t, Picks Blue/Red, Bans Blue/Red)     |
                  +--------------------------------------------------+
                                           |
                    +----------------------+----------------------+
                    |                                             |
                    v                                             v
     +------------------------------+              +------------------------------+
     |   XGBoost Predictive Engine   |              |      Dynamic RAG Engine      |
     |   (Draft Representation X)   |              |  (Patch & Evidence Corpus)   |
     +------------------------------+              +------------------------------+
                    |                                             |
                    v                                             v
     +------------------------------+              +------------------------------+
     |      SHAP Attribution        |              |  Grounded Evidence Excerpts  |
     |  (Feature Impact Breakdown)  |              |  (Counters, Synergies, Notes)|
     +------------------------------+              +------------------------------+
                    |                                             |
                    +----------------------+----------------------+
                                           |
                                           v
                  +--------------------------------------------------+
                  |                 LLM Coach Prompt                 |
                  |  [Draft Context + SHAP Drivers + RAG Evidence]   |
                  +--------------------------------------------------+
                                           |
                                           v
                  +--------------------------------------------------+
                  |         Actionable Coaching Recommendation       |
                  |  (Recommendation + Tactical Rationale + Caveats) |
                  +--------------------------------------------------+
```

---

## 2. Tahap 7: Simulasi Data Availability (Scenarios A, B, C)

Untuk membuktikan secara empiris kontribusi setiap lapisan data terhadap kemampuan adaptasi sistem, kami merancang tiga skenario ketersediaan informasi (*data availability scenarios*):

### Scenario A — Static Knowledge (Baseline Knowledge Store)
- **Definisi**: Mengasumsikan sistem hanya mengetahui mekanik dasar game, atribut statis hero, dan pembagian role tradisional. Tidak memiliki akses ke win rate turnamen, patch notes aktif, maupun contest priority.
- **Fitur yang Tersedia (18 Fitur)**:
  - Role binary indicators (`blue_has_tank`, `red_has_mage`, dll. — 12 fitur).
  - Role diversity & duplicates (`distinct_role_count`, `duplicate_roles` — 4 fitur).
  - Static base attributes (`blue_total_base_hp`, `diff_total_base_hp` — 2 fitur).
- **Karakteristik**: Tahan terhadap overfitting meta sementara, namun buta (*blind*) terhadap hero overpower (OP) akibat buff tersembunyi.

### Scenario B — Patch-Aware Knowledge (Static + Patch Notes)
- **Definisi**: Menambahkan pemahaman tentang penyesuaian resmi developer pada patch yang sedang dimainkan (buff, nerf, revamp, dan item changes).
- **Fitur Tambahan (8 Fitur Tambahan, Total 26 Fitur)**:
  - Indikator hero buffed/nerfed pada patch aktif (`blue_buffed_count`, `red_nerfed_count`, `diff_buffed_count`, dll.).
  - Total adjustments pada tim.
- **Karakteristik**: Mampu mendeteksi bahwa hero yang di-nerf cenderung melemah, namun belum mengetahui apakah pro player benar-benar menggunakannya secara efektif dalam turnamen.

### Scenario C — Dynamic Meta Knowledge (Static + Patch + Recent Evidence)
- **Definisi**: Lapisan data terlengkap yang mengintegrasikan bukti empiris dari pertandingan kompetitif terkini (*recent matches*) dan snapshot tier meta.
- **Fitur Tambahan (24 Fitur Tambahan, Total 50 Fitur)**:
  - `diff_avg_pro_wr`, `diff_avg_pro_contest_rate`.
  - `net_counter_advantage` (dari observed head-to-head matchups).
  - `blue_meta_strength_idx`, `red_meta_strength_idx`, `diff_meta_strength_idx`.
  - Tier S & Tier A counts (`diff_tier_s_count`, `diff_tier_s_a_count`).
- **Karakteristik**: Representasi holistik yang menangkap respons praktis tim profesional terhadap patch baru.

---

## 3. Tahap 8: Data Efficiency Experiment Protocol

Tujuan utama eksperimen ini adalah **mengukur batas minimum data pertandingan terkini ($N$) yang dibutuhkan sistem untuk beradaptasi secara optimal pasca-rilis patch**.

### 1. Ukuran Sampel Recent Matches ($N$)
Evaluasi akan dijalankan pada variasi rentang data historis terkini:
- $N = 25$ recent matches (Early meta exploration, ~1 minggu pasca patch).
- $N = 50$ recent matches (Mid meta consolidation, ~2 minggu pasca patch).
- $N = 100$ recent matches (Mature meta, data turnamen skala penuh).
- $N = 200$ recent matches (Cross-regional league data).
- $N = 500$ recent matches (Asymptotic upper-bound benchmark).

### 2. Protokol Time-Series Splitting & Anti-Leakage
- **No Random Shuffling**: Random K-Fold dilarang keras karena mencampuradukkan pertandingan masa depan ke masa lalu.
- **Chronological Walk-Forward Validation**:
  - Untuk setiap window $N$, data dilatih pada interval $[t - N, t - 1]$ dan dievaluasi secara out-of-sample pada batch pertandingan di waktu $t$.
- **Expanding Window vs Sliding Window**:
  - *Sliding Window*: Menguji apakah membuang match lama yang berbeda patch meningkatkan akurasi.
- **Repeated Experimentation**:
  - Pengujian dijalankan dengan 5 random seed yang mengontrol inisialisasi subsampling dan bootstrap: `seed ∈ [42, 123, 456, 789, 2026]`.

---

## 4. Tahap 11: Definisi Baseline Model

Untuk mengevaluasi keunggulan arsitektur yang diusulkan (*Proposed Method*), kami mendefinisikan 5 sistem pembanding:

| Baseline | Komponen Utama | Karakteristik & Keterbatasan |
| :--- | :--- | :--- |
| **Baseline 1: LLM Only (Zero-Shot / Few-Shot)** | Standalone LLM tanpa data eksternal | Bergantung penuh pada bobot memori pre-training. Rawan halusinasi dan tidak mengetahui perubahan patch yang terjadi setelah knowledge cut-off date. |
| **Baseline 2: Static RAG** | LLM + Vector DB profil hero & base stats | Mengetahui role dan base HP, namun buta terhadap dinamika buff/nerf dan tren tier list turnamen. |
| **Baseline 3: Patch-Aware RAG** | LLM + RAG teks patch notes Liquipedia | Memahami catatan buff/nerf developer, namun tidak memiliki verifikasi empiris apakah hero tersebut berhasil menang di pertandingan kompetitif. |
| **Baseline 4: Dynamic RAG** | LLM + RAG (Patch + Pro Match + Meta Drift) | Memiliki seluruh dokumen bukti empiris, namun tidak memiliki model probabilitas kuantitatif untuk mengukur *win expectancy* secara presisi. |
| **PROPOSED: Dynamic Meta-Aware AI Coach** | **Dynamic RAG + XGBoost Analytics + SHAP + LLM Coach** | **Kombinasi optimal**: XGBoost menghitung probabilitas kemenangan draft, SHAP mengekstrak alasan kunci kemenangan/kekalahan, dan Dynamic RAG menyediakan justifikasi taktis yang dapat diverifikasi manusia. |

---

## 5. Tahap 12: Definisi Metrik Evaluasi Komprehensif

Evaluasi sistem dirancang mencakup seluruh spektrum: ketepatan prediktif, relevansi rekomendasi, ketepatan temu balik, kualitas penjelasan, dan efisiensi data.

### A. Prediction Metrics (Evaluasi XGBoost)
1. **Accuracy & Balanced Accuracy**:
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
2. **F1-Score (Macro & Weighted)**:
   Mengukur harmonisasi precision dan recall pada prediksi kemenangan Blue/Red.
3. **Area Under the ROC Curve (ROC-AUC)**:
   Mengukur kemampuan model membedakan draft pemenang dari draft yang kalah di berbagai threshold probabilitas.
4. **Log Loss (Cross-Entropy Loss) & Brier Score**:
   $$\text{Brier Score} = \frac{1}{M} \sum_{i=1}^{M} (p_i - y_i)^2$$
   Mengukur kalibrasi probabilitas kemenangan draft (apakah prediksi 70% win benar-benar menang 7 dari 10 kali).

### B. Recommendation Metrics (Evaluasi Rekomendasi Draft)
1. **Top-1 / Top-3 / Top-5 Pick Accuracy**:
   $$\text{Top-}K \text{ Accuracy} = \frac{1}{M} \sum_{i=1}^{M} \mathbb{I}(\text{Actual Pick}_i \in \text{Top-}K \text{ Recommendations})$$
2. **Counter Pick Quality Index (CPQI)**:
   Mengukur apakah hero rekomendasi memiliki observed winrate $> 50\%$ melawan carry musuh.

### C. Meta Adaptation Metrics
1. **Spearman Rank Correlation ($\rho$)**:
   $$\rho = 1 - \frac{6 \sum d_i^2}{n(n^2 - 1)}$$
   Mengukur korelasi urutan prioritas hero yang diprediksi model terhadap urutan contest rate aktual pada patch baru.
2. **Freshness Index**:
   Seberapa cepat ranking rekomendasi sistem berubah mengikuti rilis patch notes baru ($t \le 3$ hari vs $t > 14$ hari).

### D. RAG Retrieval Metrics
1. **Retrieval Precision@K & Recall@K**:
   Apakah dokumen yang ditarik relevan dengan hero yang sedang dibahas di draft.
2. **Context Grounding / Faithfulness**:
   Persentase klaim dalam output LLM yang secara eksplisit didukung oleh teks dokumen yang diretrieve (skor 0.0–1.0).
3. **Hallucination Rate**:
   Frekuensi LLM mereferensikan angka stat atau perubahan skill yang tidak ada dalam dokumen RAG.

### E. Coaching Quality & Explainability
1. **Recommendation Consistency**:
   Konsistensi saran taktis ketika input draft diberikan permutasi urutan pick yang identik.
2. **Explanation Plausibility (Human Expert Likert 1–5)**:
   Penilaian coach/analis MLBB profesional terhadap kelayakan dan ketajaman analisis taktis.
3. **SHAP Alignment**:
   Tingkat kesesuaian narasi LLM dengan fitur dengan nilai mutlak SHAP terbesar.

### F. Data Efficiency Curve
- Plot kurva performa ($\text{ROC-AUC}$ dan $\text{Top-3 Accuracy}$) terhadap $N \in [25, 50, 100, 200, 500]$.
- Menentukan titik *elbow / diminishing return* di mana penambahan match historis tidak lagi memberikan peningkatan performa signifikan.

---

## 6. Readiness Verification Checklist

| Kriteria Kesiapan | Status | Bukti / File Verifikasi |
| :--- | :---: | :--- |
| Dataset Bersih & Terstruktur | **READY** | 5 CSV utama di `mlbb_dynamic_dataset/processed/` |
| Zero Critical Anomalies | **PASSED** | 0 anomali terdeteksi di `reports/dataset_audit.json` |
| Draft State Reconstruction | **READY** | 1,139 state di `mlbb_dynamic_dataset/processed/draft_states.csv` |
| Meta Drift Quantification | **READY** | 133 hero drift score di `mlbb_dynamic_dataset/processed/meta_drift.csv` |
| Candidate Feature Matrix | **READY** | 50 fitur terdokumentasi di `reports/feature_dictionary.csv` |
| Data Leakage Boundaries | **ESTABLISHED**| Dokumen panduan batas keputusan di `reports/leakage_report.md` |
| RAG Document Corpus | **READY** | 471 dokumen terindeks di `mlbb_dynamic_dataset/rag_documents/` |
| Grounded Coaching Cases | **READY** | 6 skenario kasus di `mlbb_dynamic_dataset/processed/coaching_cases.json` |
| **Model Training Execution** | **HOLD** | **Tidak ada training yang dijalankan sesuai protokol penelitian** |
