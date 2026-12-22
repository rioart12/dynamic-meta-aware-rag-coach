# Formal Meta Status Transition Rules & Classification Governance
## Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang

**Principle**: Purely deterministic and transparent thresholding independent of ML model outcomes.

---

## 1. Classification Categories

Setiap hero dievaluasi per transisi patch berurutan ($t-1 \to t$) berdasarkan perubahan Contest Rate ($\Delta \text{CR} = \text{Pick\%}_t + \text{Ban\%}_t - \text{CR}_{t-1}$) dan pergeseran Tier ($\Delta \text{Tier}$):

| Transition Category | Mathematical Criteria | Esports Operational Meaning |
| :--- | :--- | :--- |
| **SURGING** | $\Delta \text{CR} \ge +15.0\%$ **OR** $\Delta \text{Tier} \ge +2$ | Hero yang mendadak naik daun menjadi prioritas pick/ban turnamen. |
| **STABLE** | $|\Delta \text{CR}| \le 10.0\%$ **AND** $|\Delta \text{Tier}| \le 1$ | Hero pilar meta yang konsisten diandalkan lintas patch. |
| **DECLINING** | $-25.0\% \le \Delta \text{CR} \le -10.0\%$ **OR** $\Delta \text{Tier} = -1$ | Hero yang mulai tergeser oleh penyesuaian strategi atau counter pick baru. |
| **COLLAPSING** | $\Delta \text{CR} < -25.0\%$ **OR** $\Delta \text{Tier} \le -2$ | Hero yang jatuh bebas dari prioritas utama (jatuh ke non-meta). |

---

## 2. Immutability Guarantee
Aturan ini bersifat a priori dan terkunci secara metodologis untuk seluruh pengujian longitudinal berikutnya.