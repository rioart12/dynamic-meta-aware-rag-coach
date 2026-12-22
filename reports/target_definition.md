# Research Target Definition & Decision Boundary Specification
## “Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics”

**Dataset Version**: `EXP-BASE-v1.0`  
**Governing Principle**: Strict pre-experimental lock. Target definition is immutable and cannot be altered retrospectively based on model performance.

---

## 1. Primary Target Definition

The primary supervised prediction target for all competitive match evaluations is defined as:

$$\mathbf{y} = \text{is\_blue\_win} \in \{0, 1\}$$

Where:
- $\mathbf{y} = 1$: Blue Side team secures the match victory (Nexus / Crystal destroyed, or opponent surrender).
- $\mathbf{y} = 0$: Blue Side team suffers defeat (Red Side team wins).

### Empirical Distribution in `EXP-BASE-v1.0` (286 Matches):
- **Blue Side Wins**: 136 matches (**47.55%**)
- **Red Side Wins**: 150 matches (**52.45%**)
- **Target Balance**: Highly balanced (~48:52), establishing a natural zero-intelligence majority class baseline of **52.45%**.

---

## 2. Decision Points & Temporal Availability

To prevent temporal and operational data leakage, our research architecture establishes two distinct, immutable decision points:

```
Timeline:
------------------------------------------------------------------------------------>
[Pre-Draft] -------> [During-Draft (Turn 1..20)] -------> [Pre-Match (5v5 Final)] -------> [Post-Match]
      |                              |                                |                         |
Decision Point 1             Decision Point 1                 Decision Point 2             (FORBIDDEN)
(Meta Strategy)            (Coaching Recommendations)       (Match Win Prediction)      (Target Leakage)
```

### Decision Point 1: Pre-Draft & During-Draft (Tactical AI Coaching)
- **Operational Objective**: Recommend hero picks, suggest bans, detect counter matchups, and advise composition synergies as draft unfolds sequentially from Turn 1 to Turn 20.
- **Allowed Features**:
  - Historical hero performance metrics prior to match date ($t_{\text{stat}} < t_{\text{match}}$).
  - Active balance patch notes released prior to match date.
  - Base level-1 hero attributes (Base HP, Physical Attack, Armor, Attack Speed).
  - Heroes locked in by Blue and Red teams up to current turn $k \in [1, 20]$.
- **Strictly Prohibited**:
  - Heroes picked in future turns ($> k$).
  - Post-draft final synergy scores before all 10 heroes are chosen.
  - In-game telemetry, match duration, gold differential, and match outcome.

### Decision Point 2: Post-Draft / Pre-Match (Match Win Probability Prediction)
- **Operational Objective**: Estimate the win probability $P(\text{is\_blue\_win} = 1 \mid \mathbf{X}_{\text{draft}})$ immediately after the 20th draft action is finalized and before players enter the Land of Dawn.
- **Allowed Features**:
  - Full 5v5 composition indicators (`blue_has_tank`, `red_has_mage`, role balance).
  - Aggregate base stat differentials (`diff_total_base_hp`, `diff_total_phys_atk`).
  - Historical patch adjustment counts (`blue_buffed_count`, `red_nerfed_count`).
  - Expanding historical window hero win rate differentials (`diff_avg_pro_wr`).
  - Historical counter hit counts between final 5 Blue vs 5 Red heroes.
- **Strictly Prohibited**:
  - Duration of match (`duration_seconds`, `duration_str`).
  - Series score progression (`series_score`, `game_number` outcome correlation).
  - Post-match individual stats (KDA, GPM, turret kills, Lord/Turtle takes).
  - Any variable generated during or after the gameplay phase.

---

## 3. Immutability Guarantee

This target definition is formally frozen for all subsequent benchmark experiments (`E01` through `E06`). Altering target formulations (such as switching from Blue win to Favorite team win or predicting duration) is prohibited without issuing an incremented dataset version (`EXP-BASE-v2.0`).
