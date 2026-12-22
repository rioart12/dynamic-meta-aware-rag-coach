# Pre-Registered Dynamic Retrieval Formula (Experiment E05)

**Study**: Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics  
**Protocol Version**: E05-FORMULA-v1.0  
**Registration Status**: LOCKED A PRIORI (Prior to Retrieval Benchmark Execution)

---

## 1. Mathematical Formulation

The Dynamic Meta-Aware Retrieval Engine calculates an aggregated relevance score $S(d, q)$ for candidate document $d$ with respect to coaching query $q$ as follows:

$$S(d, q) = w_1 \cdot S_{\text{lexical}}(d, q) + w_2 \cdot S_{\text{recency}}(d, q) + w_3 \cdot S_{\text{patch}}(d, q) + w_4 \cdot S_{\text{source}}(d)$$

Subject to the **Strict Temporal Pruning Constraint**:
$$\mathcal{D}_{\text{admissible}}(q) = \left\{ d \in \mathcal{C} \mid t_d \le t_q \ \land \ \text{patch\_released}(p_d) \le \text{patch\_released}(p_q) \right\}$$
where:
- $\mathcal{C}$ is the total document corpus ($N = 700$).
- $t_d$ is the timestamp (release date) of document $d$.
- $t_q$ is the decision date of query $q$.
- $p_d$ is the patch version of document $d$.
- $p_q$ is the target/decision patch version of query $q$.
- If $d \notin \mathcal{D}_{\text{admissible}}(q)$, then $S(d, q) = -\infty$ (pruned completely prior to ranking).

---

## 2. Fixed Pre-Registered Weights

The weighting coefficients are locked *a priori* as follows:

| Component | Weight | Symbol | Rationale |
| :--- | :---: | :---: | :--- |
| **Lexical Relevance** | **0.40** | $w_1$ | Primary semantic anchor ensuring the retrieved document matches entities (heroes, skills, draft concepts). |
| **Temporal Recency** | **0.25** | $w_2$ | Strongly discounts stale information within the admissible window. |
| **Patch Compatibility** | **0.20** | $w_3$ | Prioritizes documents evaluated under identical game mechanics and balance adjustments. |
| **Source Priority** | **0.15** | $w_4$ | Empirically privileges verified competitive esports executions and official balance notes over static catalog data. |
| **Total** | **1.00** | $\sum w_i$ | Unit sum constraint. |

---

## 3. Component Scoring Definitions

### 3.1 Lexical Score ($S_{\text{lexical}}$)
Computed using deterministic BM25 score normalized across candidate documents:
$$S_{\text{lexical}}(d, q) = \frac{\text{BM25}(d, q) - \min_{d'} \text{BM25}(d', q)}{\max_{d'} \text{BM25}(d', q) - \min_{d'} \text{BM25}(d', q) + \epsilon} \in [0, 1]$$
where standard BM25 parameters are set to $k_1 = 1.5, b = 0.75$.

### 3.2 Recency Score ($S_{\text{recency}}$)
Measures the temporal proximity of the document relative to the query decision date using exponential decay:
$$S_{\text{recency}}(d, q) = \exp\left( - \frac{\Delta t(d, q)}{\tau} \right)$$
where:
- $\Delta t(d, q) = \max\left(0, (t_q - t_d)_{\text{days}}\right)$ is the age of document $d$ relative to decision date $t_q$.
- $\tau = 60.0\text{ days}$ is the characteristic half-life parameter (roughly 2 competitive balance patch cycles).

### 3.3 Patch Compatibility Score ($S_{\text{patch}}$)
Evaluates game state congruence:
$$S_{\text{patch}}(d, q) = \begin{cases}
1.00 & \text{if } p_d = p_q \text{ (Identical patch)} \\
0.60 & \text{if } p_d = p_{q-1} \text{ (Immediate preceding patch)} \\
0.25 & \text{if } p_d < p_{q-1} \text{ (Older historical patch)} \\
0.00 & \text{if } p_d > p_q \text{ (Future patch — also strictly pruned by constraint)}
\end{cases}$$

### 3.4 Source Priority Score ($S_{\text{source}}$)
Determined by document authority and empirical reliability:
- `esports_match_record` (Pro Match Evidence): **1.00**
- `official_patch_notes` (Patch Changes): **0.90**
- `derived_drift_analytics` (Meta Drift & Transitions): **0.80**
- `structured_feature_store` (Hero Knowledge): **0.70**

---

## 4. Ablation Study Configurations

To isolate the individual contribution of each component, 4 configurations are benchmarked:

1. **Config A (Static Lexical Only)**:
   - $w_1 = 1.00, w_2 = 0, w_3 = 0, w_4 = 0$.
   - Admissible pool = entire corpus $\mathcal{C}$ (NO temporal or patch constraints).
2. **Config B (Lexical + Temporal Filter)**:
   - $w_1 = 1.00, w_2 = 0, w_3 = 0, w_4 = 0$.
   - Admissible pool = $\{ d \in \mathcal{C} \mid t_d \le t_q \}$.
3. **Config C (Lexical + Temporal + Patch Filter)**:
   - $w_1 = 1.00, w_2 = 0, w_3 = 0, w_4 = 0$.
   - Admissible pool = $\mathcal{D}_{\text{admissible}}(q)$ (Temporal + Patch compatibility hard filter).
4. **Config D (Full Proposed Dynamic Meta-Aware RAG)**:
   - $w_1 = 0.40, w_2 = 0.25, w_3 = 0.20, w_4 = 0.15$.
   - Admissible pool = $\mathcal{D}_{\text{admissible}}(q)$ with full multi-factor re-ranking.
