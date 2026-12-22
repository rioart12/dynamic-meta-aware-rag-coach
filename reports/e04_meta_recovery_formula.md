# Formal Meta Recovery Score Formulation & Evaluation Protocol
## Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang
### Experiment E04 — Data Efficiency & Meta Recovery

**Document Status**: Pre-registered Mathematical Specification (Locked Prior to Empirical Execution)  
**Research Version**: `EXP-E04-PRE-v1.0`  

---

## 1. Objective & Principle
Dalam konteks pergeseran meta pasca-transisi patch, sistem AI Coach harus mampu merekonstruksi lanskap prioritas hero (*hero meta ranking*) secepat mungkin menggunakan sampel data pertandingan terbaru yang minimal (*data efficiency*).

Untuk mengukur sejauh mana augmentasi $N$ pertandingan terbaru ($N \in \{25, 50, 100, 150, 200\}$) berhasil merekonstruksi meta aktual pada patch target secara objektif dan transparan, dirumuskan **Meta Recovery Score (MRS)**.

Formula ini ditetapkan secara *a priori* untuk mencegah bias seleksi *post-hoc*.

---

## 2. Mathematical Definition

Meta Recovery Score didefinisikan sebagai rata-rata tertimbang dari tiga metrik ranking non-parametrik terstandarisasi:

$$\text{MRS} = \frac{1}{3} \left( \tilde{\rho}_s + \text{Overlap}_{10} + \text{Overlap}_{20} \right)$$

Di mana:

### A. Normalized Spearman Rank Correlation ($\tilde{\rho}_s$)
Mengukur konsistensi urutan prioritas seluruh hero yang aktif dalam pool kompetitif:

$$\tilde{\rho}_s = \frac{\rho_s + 1}{2} \in [0, 1]$$

- $\rho_s$: Koefisien korelasi peringkat Spearman antara ranking hero hasil estimasi model (Condition A: Historical-only vs Condition B: Recent-N Augmented) dan ranking observasi empiris aktual pada patch target.
- Transformasi linier menormalisasi rentang Spearman $[-1, 1]$ ke dalam interval terstandarisasi $[0, 1]$.

### B. Top-10 Meta Overlap ($\text{Overlap}_{10}$)
Mengukur proporsi kesesuaian komposisi 10 hero prioritas utama (Core Meta Pool / Tier S & A):

$$\text{Overlap}_{10} = \frac{|\mathcal{H}^{\text{est}}_{10} \cap \mathcal{H}^{\text{obs}}_{10}|}{10} \in [0, 1]$$

- $\mathcal{H}^{\text{est}}_{10}$: Himpunan 10 hero dengan contest rate estimasi tertinggi.
- $\mathcal{H}^{\text{obs}}_{10}$: Himpunan 10 hero dengan contest rate aktual tertinggi pada patch target.

### C. Top-20 Meta Overlap ($\text{Overlap}_{20}$)
Mengukur cakupan hero tier sekunder (Extended Tactical Pool):

$$\text{Overlap}_{20} = \frac{|\mathcal{H}^{\text{est}}_{20} \cap \mathcal{H}^{\text{obs}}_{20}|}{20} \in [0, 1]$$

- $\mathcal{H}^{\text{est}}_{20}$: Himpunan 20 hero dengan contest rate estimasi tertinggi.
- $\mathcal{H}^{\text{obs}}_{20}$: Himpunan 20 hero dengan contest rate aktual tertinggi pada patch target.

---

## 3. Predefined Meaningful Recovery Threshold

Berdasarkan Section 16 dari protokol penelitian, kriteria pemulihan performa yang bermakna (*Meaningful Recovery Threshold*) dikunci secara *a priori* sebagai berikut:

$$\text{Meaningful Recovery} \iff \Delta\text{ROC-AUC} \ge +0.05 \quad \text{AND} \quad \Delta\text{Brier} \le -0.02$$

Di mana:
- $\Delta\text{ROC-AUC} = \text{ROC-AUC}_{\text{recent-}N} - \text{ROC-AUC}_{\text{historical-only}}$
- $\Delta\text{Brier} = \text{Brier}_{\text{recent-}N} - \text{Brier}_{\text{historical-only}}$ (penurunan skor Brier menandakan kalibrasi probabilitas yang semakin akurat).

Jika sebuah konfigurasi memenuhi kedua kriteria di atas pada $N$ terkecil, maka nilai tersebut ditetapkan sebagai **Minimum Effective $N$ ($N^*$)**. Jika tidak ada konfigurasi yang memenuhi ambang batas, hasil diklasifikasikan secara formal sebagai:
```text
NO RECOVERY THRESHOLD REACHED
```

---

## 4. Diminishing Returns Criterion

Untuk mengevaluasi kejenuhan efisiensi data lintas ukuran jendela bertahap ($N_1 \to N_2$):

$$\text{Marginal Gain}(\Delta N) = \frac{\text{Metric}(N_2) - \text{Metric}(N_1)}{N_2 - N_1}$$

Jika $\text{Marginal Gain}(N_2 \to N_3) < \text{Marginal Gain}(N_1 \to N_2)$ dengan arah perbaikan yang melandai, maka fenomena *diminishing returns* terkonfirmasi secara empiris.
