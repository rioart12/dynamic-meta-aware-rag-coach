# MLBB Research: Comprehensive Scientific Risk Assessment

**Generated**: `2026-09-03T08:07:41.781319+00:00`  
**Research Topic**: Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang  

---

## 1. Risk Summary Matrix

| Risk ID | Risk Name | Severity | Core Vulnerability | Primary Mitigation |
| :--- | :--- | :---: | :--- | :--- |
| `RISK-01` | Small Sample Size | **CRITICAL** | Hanya 57 pertandingan kompetitif yang tersedia dari M5 Knock... | Gunakan model linear berbobot regularisasi L1/L2 k... |
| `RISK-02` | Extreme Feature-to-Sample Ratio (N < P) | **CRITICAL** | Candidate feature matrix memiliki 50 fitur dibandingkan 57 s... | Lakukan seleksi fitur agresif (pangkas ke 5-8 fitu... |
| `RISK-03` | Temporal Mismatch Across Data Sources | **HIGH** | Data pertandingan berasal dari Desember 2023 (M5), sedangkan... | Terapkan isolasi temporal ketat (Temporal RAG Filt... |
| `RISK-04` | Single-Patch Homogeneity in Matches | **HIGH** | 100% dari 57 pertandingan berlangsung pada Patch 1.8.44. Tid... | Evaluasi adaptasi patch wajib dilakukan pada level... |
| `RISK-05` | Pro vs. Ranked Distribution Disparity | **MEDIUM** | Pola draft pro tournament sangat terkoordinasi (5-man stack)... | Dokumentasikan Pro vs Ranked Gap (pro_ranked_meta_... |
| `RISK-06` | Selection Bias Toward Late Tournament Matches | **HIGH** | Dataset M5 hanya mencakup Knockout Stage (tim-tim elit terku... | Anotasi bahwa representasi draft mewakili meta pun... |
| `RISK-07` | In-Sample Target Leakage in Aggregated Hero Win Rates | **CRITICAL** | Jika hero win rate dihitung dari 57 match dan digunakan memp... | Wajibkan Out-of-Fold (OOF) target encoding atau hi... |
| `RISK-08` | Insufficient Real-Time Match Inflow | **HIGH** | Tidak ada pipeline streaming match otomatis yang memperbarui... | Manfaatkan snapshot web terjadwal (mlbbadvisor / m... |
| `RISK-09` | Lack of Ground-Truth Coaching Labels | **HIGH** | Tidak ada label manual dari coach profesional berlisensi unt... | Gunakan expert Likert evaluation protocol (1-5 sca... |
| `RISK-10` | Premature Model Training Risk | **CRITICAL** | Melatih XGBoost secara terburu-buru sebelum menyelesaikan ma... | Terapkan aturan ketat: Tahan pelatihan model hingg... |

---

## 2. In-Depth Scientific Analysis & Actionable Protocols

### `RISK-01`: Small Sample Size
- **Severity Level**: `CRITICAL`
- **Scientific Description**: Hanya 57 pertandingan kompetitif yang tersedia dari M5 Knockout. Jumlah sampel ini sangat kecil untuk pemodelan machine learning supervised berskala turnamen.
- **Empirical Impact**: Variansi estimasi tinggi; estimasi parameter XGBoost sangat rentan overfitting.
- **Enforced Mitigation Protocol**: Gunakan model linear berbobot regularisasi L1/L2 ketat, fokus pada RAG grounded reasoning, dan akuisisi tambahan 100-300 match dari MPL ID/PH sebelum melatih non-linear deep trees.

### `RISK-02`: Extreme Feature-to-Sample Ratio (N < P)
- **Severity Level**: `CRITICAL`
- **Scientific Description**: Candidate feature matrix memiliki 50 fitur dibandingkan 57 sampel (rasio ~1:1.1). Jika dibagi menjadi training set (34 sampel), dimensi fitur melebihi jumlah sampel.
- **Empirical Impact**: Curse of dimensionality; korelasi semu (spurious correlations) pada split kecil.
- **Enforced Mitigation Protocol**: Lakukan seleksi fitur agresif (pangkas ke 5-8 fitur komposit utama) atau gunakan PCA/komponen utama sebelum training.

### `RISK-03`: Temporal Mismatch Across Data Sources
- **Severity Level**: `HIGH`
- **Scientific Description**: Data pertandingan berasal dari Desember 2023 (M5), sedangkan snapshot Meta Advisor berasal dari Agustus 2026 (Patch 2.1.88).
- **Empirical Impact**: Anachronistic reasoning jika data 2026 digunakan untuk menjelaskan match 2023.
- **Enforced Mitigation Protocol**: Terapkan isolasi temporal ketat (Temporal RAG Filter). Jangan mencampuradukkan fitur multi-tahun.

### `RISK-04`: Single-Patch Homogeneity in Matches
- **Severity Level**: `HIGH`
- **Scientific Description**: 100% dari 57 pertandingan berlangsung pada Patch 1.8.44. Tidak ada variasi patch di dalam data match.
- **Empirical Impact**: Model ML tidak dapat belajar bagaimana performa hero bereaksi terhadap perubahan patch (*zero patch-adaptation training signal*).
- **Enforced Mitigation Protocol**: Evaluasi adaptasi patch wajib dilakukan pada level RAG reasoning dan longitudinal meta drift, bukan pada evaluasi akurasi XGBoost single-patch.

### `RISK-05`: Pro vs. Ranked Distribution Disparity
- **Severity Level**: `MEDIUM`
- **Scientific Description**: Pola draft pro tournament sangat terkoordinasi (5-man stack), berbeda drastis dari ranked publik (solo/duo queue).
- **Empirical Impact**: Rekomendasi coach yang dioptimalkan untuk tim profesional bisa gagal jika diterapkan pada ranked biasa.
- **Enforced Mitigation Protocol**: Dokumentasikan Pro vs Ranked Gap (pro_ranked_meta_gap.csv) dan sediakan mode pembinaan terpisah (Pro Mode vs Ranked Mode).

### `RISK-06`: Selection Bias Toward Late Tournament Matches
- **Severity Level**: `HIGH`
- **Scientific Description**: Dataset M5 hanya mencakup Knockout Stage (tim-tim elit terkuat), mengabaikan Wildcard dan Group Stage.
- **Empirical Impact**: Hero pool menyempit menjadi hanya 62 hero yang diperebutkan tim teratas.
- **Enforced Mitigation Protocol**: Anotasi bahwa representasi draft mewakili meta puncak kompetisi elit.

### `RISK-07`: In-Sample Target Leakage in Aggregated Hero Win Rates
- **Severity Level**: `CRITICAL`
- **Scientific Description**: Jika hero win rate dihitung dari 57 match dan digunakan memprediksi match di dalamnya, target match bocor ke input.
- **Empirical Impact**: Akurasi training semu tinggi yang gagal total di data masa depan.
- **Enforced Mitigation Protocol**: Wajibkan Out-of-Fold (OOF) target encoding atau historical baseline pre-tournament.

### `RISK-08`: Insufficient Real-Time Match Inflow
- **Severity Level**: `HIGH`
- **Scientific Description**: Tidak ada pipeline streaming match otomatis yang memperbarui dataset harian secara kontinu.
- **Empirical Impact**: Sistem rentan kehilangan relevansi saat patch baru rilis tanpa update data.
- **Enforced Mitigation Protocol**: Manfaatkan snapshot web terjadwal (mlbbadvisor / mlbblab) untuk mempertahankan kesegaran RAG.

### `RISK-09`: Lack of Ground-Truth Coaching Labels
- **Severity Level**: `HIGH`
- **Scientific Description**: Tidak ada label manual dari coach profesional berlisensi untuk mengevaluasi apakah saran teks RAG bernilai taktis tinggi.
- **Empirical Impact**: Evaluasi kualitas coaching bergantung pada metrik proksi atau penilaian heuristik.
- **Enforced Mitigation Protocol**: Gunakan expert Likert evaluation protocol (1-5 scale) dengan multi-annotator agreement (Cohen's Kappa).

### `RISK-10`: Premature Model Training Risk
- **Severity Level**: `CRITICAL`
- **Scientific Description**: Melatih XGBoost secara terburu-buru sebelum menyelesaikan masalah N < P dan validitas temporal.
- **Empirical Impact**: Pemborosan komputasi dan publikasi temuan saintifik yang cacat metodologis.
- **Enforced Mitigation Protocol**: Terapkan aturan ketat: Tahan pelatihan model hingga protokol OOF dan data ekspansi siap.
