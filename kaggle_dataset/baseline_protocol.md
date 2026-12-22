# Scientific Baseline Protocol: Expanding Window Non-ML Benchmarks
## “Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics”

**Dataset Version**: `EXP-BASE-v1.0`  
**Generated**: `2026-09-03T08:57:32.721989+00:00`  

---

## 1. Baseline Mathematical Formulations

Seluruh baseline dievaluasi menggunakan **Expanding Chronological Window** untuk menjamin tidak adanya kebocoran masa depan (*zero look-ahead bias*):

### Baseline 1: Majority Class
Memprediksi kelas mayoritas empiris yang teramati pada jendela pertandingan sebelumnya:
$$\hat{y}_t = \mathbb{I}\left( \frac{1}{t-1}\sum_{i=1}^{t-1} y_i \ge 0.5 \right)$$
- **Akurasi Global**: **`55.24%`**
- **Akurasi Expanding Window**: **`53.50%`**

### Baseline 2: Empirical Random Guess
Prediksi probabilistik biner mengikuti ekspektasi distribusi marjinal historis:
$$\mathbb{E}[\text{Acc}_t] = p_t^2 + (1 - p_t)^2$$
- **Akurasi Teoretis Rata-rata**: **`50.57%`**

### Baseline 3: Expanding Historical Draft Heuristic
Skor kualitas draft dihitung murni dari statistik kemenangan hero pada pertandingan sebelum $t$ menggunakan perataan Laplace:
$$\text{Score}(h, t) = \frac{w_{h, <t} + 1}{n_{h, <t} + 2}$$
$$\hat{y}_t = \mathbb{I}\left( \sum_{h \in \text{Blue}} \text{Score}(h, t) \ge \sum_{h \in \text{Red}} \text{Score}(h, t) \right)$$
- **Akurasi Total (286 Matches)**: **`50.35%`**
- **Akurasi Post-Burn-In (Match > 20)**: **`50.00%`**

---

## 2. Benchmark Hurdle for Supervised Machine Learning

| Benchmark Tier | Model Type | Validation Accuracy Threshold | Scientific Rationale |
| :--- | :---: | :---: | :--- |
| **Tier 0 (Zero-Intelligence)** | Majority Class | `53.50%` | Floor threshold minimum |
| **Tier 1 (Uninformed Guess)** | Empirical Random | `50.57%` | Probabilistic coin toss |
| **Tier 2 (Domain Heuristic)** | Expanding Draft Score | **`50.00%`** | Standard ML model (XGBoost) **harus melampaui ambang batas ini** |