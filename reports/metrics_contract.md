# Metrics Contract & Evaluation Governance
## “Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics”

**Dataset Version**: `EXP-BASE-v1.0`  
**Purpose**: Mengikat seluruh definisi matematis metrik evaluasi secara formal agar tidak dapat diubah setelah melihat hasil eksperimen.

---

## 1. Predictive Performance Metrics (Supervised Win Prediction)

Untuk memprediksi probabilitas kemenangan $\hat{p}_i = P(y_i = 1 \mid \mathbf{x}_i)$:

1. **Classification Accuracy**:
   $$\text{Accuracy} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}(\hat{y}_i = y_i), \quad \text{di mana } \hat{y}_i = \mathbb{I}(\hat{p}_i \ge 0.5)$$
2. **Balanced F1-Score**:
   Harmonic mean dari Precision dan Recall pada kelas minoritas (Blue Side):
   $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
3. **Area Under the ROC Curve (ROC-AUC)**:
   Mengukur kemampuan diskriminasi model probabilistik tanpa tergantung pada ambang batas klasifikasi 0.5:
   $$\text{ROC-AUC} = \frac{\sum_{i \in \text{Positive}} \text{Rank}(p_i) - \frac{N_{\text{pos}}(N_{\text{pos}}+1)}{2}}{N_{\text{pos}} \cdot N_{\text{neg}}}$$
4. **Brier Score (Probabilistic Calibration Loss)**:
   Rata-rata selisih kuadrat antara probabilitas prediksi dan outcome aktual:
   $$\text{Brier} = \frac{1}{N} \sum_{i=1}^N (\hat{p}_i - y_i)^2 \in [0, 1]$$
   Model yang terkalibrasi dengan baik memiliki Brier Score yang mendekati nol ($< 0.22$).
5. **Logarithmic Loss (Binary Cross-Entropy)**:
   $$\text{LogLoss} = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right]$$
6. **Expected Calibration Error (ECE)**:
   Mengelompokkan prediksi ke dalam $M = 10$ bin probabilitas dan mengukur deviasi antara kepercayaan model dan akurasi empiris.

---

## 2. Meta Adaptation & Ranking Metrics

Untuk mengukur pergeseran prioritas pick/ban antar versi patch:

1. **Spearman Rank Correlation Coefficient ($\rho$)**:
   $$\rho = 1 - \frac{6 \sum_{i=1}^K d_i^2}{K(K^2 - 1)}$$
   di mana $d_i = \text{Rank}_{\text{observed}}(h_i) - \text{Rank}_{\text{predicted}}(h_i)$ pada $K$ hero teratas.
2. **Kendall’s Tau ($\tau$)**:
   Mengukur proporsi pasangan concordant vs discordant:
   $$\tau = \frac{C - D}{\frac{1}{2} K(K - 1)}$$
3. **Top-$K$ Meta Overlap**:
   Persentase hero prioritas tinggi ($K \in \{5, 10, 15\}$) yang berhasil diprediksi:
   $$\text{Overlap@K} = \frac{|\mathcal{H}_{\text{predicted}} \cap \mathcal{H}_{\text{true}}|}{K} \times 100\%$$

---

## 3. Hero Recommendation Metrics

Untuk evaluasi pick recommendation pada fase draft:

1. **Top-1 Pick Accuracy**: Proporsi di mana rekomendasi peringkat #1 model dipilih oleh tim profesional.
2. **Top-3 Acceptance Rate**: Proporsi di mana hero yang dipilih tim profesional berada dalam 3 saran teratas AI.
3. **Top-5 Synergy Coverage**: Cakupan rekomendasi terhadap 5 pilihan teratas tim kompetitif.

---

## 4. RAG Retrieval Metrics

Untuk mengukur kualitas dokumen bukti yang ditarik oleh Dynamic RAG:

1. **Precision@K ($K=3$)**: Proporsi dokumen yang relevan dari $K$ dokumen teratas yang diambil.
2. **Recall@K ($K=5$)**: Proporsi dokumen bukti emas (*gold evidence*) yang berhasil diambil.
3. **Mean Reciprocal Rank (MRR)**:
   $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
4. **Temporal Leakage Rate (Zero-Tolerance Metric)**:
   Persentase dokumen masa depan ($t_{\text{doc}} > t_{\text{query}}$) yang bocor ke dalam context window. **Wajib bernilai $0.00\%$**.

---

## 5. Human Coaching Likert Dimensions

Panelis ahli esports (3 penilai independen) menilai output saran pelatih pada skala 1–5:
- **Correctness**: Akurasi fakta mekanik MLBB.
- **Evidence Grounding**: Keterikatan klaim dengan bukti data korpus RAG.
- **Tactical Actionability**: Kemudahan eksekusi saran dalam 30 detik fase draft.
- **Explanation Quality**: Kejernihan dan kepadatan penalaran esports.
- **Patch Relevance**: Keselarasan dengan catatan buff/nerf versi patch aktif.

---

## 6. Data Efficiency Metrics

- **Sample Efficiency Gradient**: Slope peningkatan akurasi per penambahan 25 match data baru ($\Delta \text{Acc} / \Delta N$).
- **Minimum Effective Sample Size ($N^*$)**: Jumlah pertandingan terkecil di mana model mencapai $\ge 95\%$ dari performa asimtotik data penuh.
