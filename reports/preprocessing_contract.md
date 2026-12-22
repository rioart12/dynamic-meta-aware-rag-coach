# Preprocessing Contract & Feature Transformation Governance
## “Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics”

**Dataset Version**: `EXP-BASE-v1.0`  
**Core Directive**: Strict formal contract specification. **No scalers or encoders may be fitted at this stage.**

---

## 1. The Cardinal Rule of Data Transformation

```
+-------------------------------------------------------------------------+
| FIT preprocessing parameters ONLY on the training fold (D_train).       |
| Apply TRANSFORM strictly to validation (D_val) and test folds (D_test). |
| NEVER fit scalers, encoders, or imputers across the entire dataset!     |
+-------------------------------------------------------------------------+
```

Violation of this rule introduces statistical data leakage (look-ahead bias in mean, standard deviation, or category vocabulary), invalidating the scientific conclusions of the research.

---

## 2. Imputation & Missing Value Strategy

| Feature Type | Strategy | Fitting Scope | Fallback Value for Unseen Tokens |
| :--- | :--- | :---: | :--- |
| **Numerical Base Stats** (e.g. `base_hp`, `phys_atk`) | Exact lookup from `hero_meta.csv` | Global Database | Class median of corresponding hero role |
| **Historical Pro Win Rate** (`pro_wr`) | Expanding historical window mean | Training Fold Only | Default neutral prior: $0.5000$ ($50.0\%$) |
| **Historical Contest Rate** (`pro_cr`) | Expanding historical window mean | Training Fold Only | Default low-presence prior: $0.0500$ ($5.0\%$) |
| **Counter Hit Matrix** | Pairwise matchup frequency | Training Fold Only | $0$ (No observed historical counter synergy) |
| **Tier Grade** | Ordinal integer map ($S=5, A=4, B=3, C=2, D=1$) | Static Deterministic | $B = 3$ (Median tier) |

---

## 3. Categorical Encoding Governance

1. **Role Indicators & Hero Flags**:
   - Encoded as binary one-hot indicators ($\{0, 1\}$) at decision time.
   - Fixed universe of 6 roles: `Tank, Fighter, Assassin, Mage, Marksman, Support`.
   - Zero out-of-vocabulary risk.
2. **Hero Identity Categoricals**:
   - Direct high-cardinality target encoding of 133 hero names is **PROHIBITED** without out-of-fold (OOF) cross-validation and smoothing parameter $m \ge 10$:
     $$S_i = \frac{n_i \cdot \bar{y}_i + m \cdot \bar{y}_{\text{global}}}{n_i + m}$$
   - In SET A and SET B, raw hero names are deliberately abstracted into aggregate differential attributes (`diff_total_base_hp`, `diff_counter_hits`) to eliminate high-cardinality overfitting.

---

## 4. Numerical Feature Scaling & Normalization

1. **Tree-Based Models (XGBoost, Random Forest, LightGBM)**:
   - Tree split algorithms are invariant to monotonic monotonic transformations.
   - Raw feature scales (e.g. HP differences $[-2000, +2000]$ and winrate differences $[-0.2, +0.2]$) can be ingested directly without distortion.
2. **Distance-Based / Linear Models (Logistic Regression, MLP, SVM)**:
   - Must apply `RobustScaler` fitted strictly on $D_{\text{train}}$:
     $$x' = \frac{x - Q_2(x)}{Q_3(x) - Q_1(x)}$$
   - `RobustScaler` is selected over `StandardScaler` to prevent outlier hero stat compositions (e.g., full-tank teams with 25,000 HP) from skewing the mean.

---

## 5. Handling Unseen Entities in Future Folds

### A. Unknown / Newly Released Heroes
- If a future test match features a newly introduced hero not present in the training fold vocabulary (e.g. *Suyou* or *Lukas* in late 2024):
  1. Base attributes are derived directly from the static Build Analyser level-1 profile.
  2. Historical win rate defaults to uninformative prior: $\mu_0 = 0.5000$.
  3. Counter interaction defaults to $0$.

### B. Unseen Balance Patches
- When evaluating on a future patch holdout (e.g., testing on Patch `1.9.32` after training on Patches `1.7.44` through `1.9.20`):
  1. Patch notes for `1.9.32` are parsed into binary indicators (`buffed`, `nerfed`, `adjusted`).
  2. Historical meta statistics are inherited from the most recent prior patch with decay factor $\lambda = 0.85$.
