# Data Efficiency Experiment Protocol
## “Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics”

**Dataset Version**: `EXP-BASE-v1.0` (286 matches)  
**Primary Research Question**:
> *Berapa jumlah pertandingan terkini minimum ($N_{\text{min}}$) yang dibutuhkan oleh AI Coach untuk merekonstruksi dan mendeteksi pergeseran meta setelah patch keseimbangan baru dirilis?*

---

## 1. Experimental Window Design

Kami merancang jendela pengamatan temporal terkini (*recent sliding/expanding windows*) pada ukuran:
$$N \in \{25, 50, 100, 150, 200\}$$

Aturan saintifik mutlak:
1. **Zero Random Sampling**: Sampel dipilih murni berdasarkan $N$ pertandingan pertama yang terjadi secara kronologis tepat setelah tanggal rilis patch ($t_{\text{patch}} < t_{\text{match}}$).
2. **Feasibility Threshold**: Jendela pengujian hanya dianggap layak (*FEASIBLE*) jika jumlah pertandingan empiris yang tersedia pada patch tersebut memenuhi $N_{\text{available}} \ge N_{\text{required}}$.

---

## 2. Feasibility Matrix Across Game Patches

| Patch Version | Tournament Context | Available Matches | Candidate Window ($N$) | Required Samples | Feasibility Status | Experimental Scope |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1.7.44** | M4 World Championship | 75 | $N = 25$ | 25 | **FEASIBLE** | Early tournament meta discovery |
| **1.7.44** | M4 World Championship | 75 | $N = 50$ | 50 | **FEASIBLE** | Mid tournament meta convergence |
| **1.7.44** | M4 World Championship | 75 | $N = 100$ | 100 | `NOT_FEASIBLE` | Melebihi total match M4 (75) |
| **1.8.20** | MPL ID Season 12 | 36 | $N = 25$ | 25 | **FEASIBLE** | Regular season seed adaptation |
| **1.8.20** | MPL ID Season 12 | 36 | $N = 50$ | 50 | `NOT_FEASIBLE` | Melebihi total match S12 (36) |
| **1.8.44** | M5 World Championship | 57 | $N = 25$ | 25 | **FEASIBLE** | Group stage draft emergence |
| **1.8.44** | M5 World Championship | 57 | $N = 50$ | 50 | **FEASIBLE** | Knockout stage meta stabilization |
| **1.8.84** | MPL ID Season 13 | 34 | $N = 25$ | 25 | **FEASIBLE** | Playoff draft adaptation |
| **1.9.20** | MPL ID Season 14 | 35 | $N = 25$ | 25 | **FEASIBLE** | Assassin revamp adaptation |
| **1.9.32** | M6 World Championship | 49 | $N = 25$ | 25 | **FEASIBLE** | Swiss stage meta shift |
| **Cross-Patch Cumulative** | Multi-Tournament | 286 | $N = 100$ | 100 | **FEASIBLE** | Multi-patch cross-generalization |
| **Cross-Patch Cumulative** | Multi-Tournament | 286 | $N = 150$ | 150 | **FEASIBLE** | Long-horizon meta trend modeling |
| **Cross-Patch Cumulative** | Multi-Tournament | 286 | $N = 200$ | 200 | **FEASIBLE** | Benchmark formal supervised learning |

---

## 3. Evaluation Metrics for Data Efficiency

Untuk setiap ukuran jendela $N$, dua metrik pemulihan meta diukur:
1. **Top-K Hero Meta Overlap**:
   Mengukur persentase hero prioritas tinggi (Top-15 pick/ban) yang berhasil diidentifikasi dari $N$ match dibandingkan dengan meta penuh turnamen:
   $$\text{Overlap@15}(N) = \frac{|\text{Top15}(N) \cap \text{Top15}_{\text{full}}|}{15}$$
2. **Spearman Rank Correlation ($\rho$)**:
   Korelasi peringkat frekuensi contest hero antara jendela terbatas $N$ dengan distribusi turnamen final:
   $$\rho(N) = 1 - \frac{6 \sum d_i^2}{K(K^2 - 1)}$$

**Hipotesis Penelitian**:
Sistem AI Coach yang dilengkapi Patch-Aware RAG diproyeksikan mampu mencapai $\text{Overlap@15} \ge 80\%$ dan $\rho \ge 0.75$ pada $N = 25$, sedangkan model tanpa RAG membutuhkan $N \ge 100$ pertandingan untuk mencapai tingkat konvergensi yang setara.
