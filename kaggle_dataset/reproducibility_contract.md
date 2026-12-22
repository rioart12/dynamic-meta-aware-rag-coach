# Reproducibility Contract & Environment Specifications
## “Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics”

**Dataset Version**: `EXP-BASE-v1.0`  
**Manifest Hash**: Reflected in [`reports/dataset_manifest.json`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/reports/dataset_manifest.json)  
**Standard Seed**: `42` (Fixed across all pseudo-random generators)

---

## 1. Randomness & Deterministic Execution

Semua proses split, shuffle in-fold (jika diterapkan), dan inisialisasi bobot wajib mengunci random seed:

```python
import os
import random
import numpy as np

RANDOM_SEED = 42
os.environ["PYTHONHASHSEED"] = str(RANDOM_SEED)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
```

Pemodelan pohon (XGBoost, Random Forest) pada fase training wajib menyertakan argumen:
`random_state = 42` dan `deterministic_histogram = True`.

---

## 2. Environment & Library Specifications

Eksekusi penelitian dijalankan pada environment Python 3.10:

| Dependency Component | Tested Environment Version | Minimum Specification | Functional Scope |
| :--- | :---: | :---: | :--- |
| **Python** | `3.10.1` | `>= 3.10.0` | Runtime environment |
| **pandas** | `2.2.2` | `>= 2.0.0` | Tabular dataset manipulation & temporal sorting |
| **numpy** | `1.26.4` | `>= 1.24.0` | Matrix algebra, statistics & vectorization |
| **scipy** | `1.13.0` | `>= 1.10.0` | Correlation metrics (Spearman, Kendall) |
| **scikit-learn** | `1.4.2` | `>= 1.3.0` | Preprocessing contracts, metrics calculation |
| **matplotlib** | `3.8.4` | `>= 3.7.0` | Publication-ready visual plotting |
| **seaborn** | `0.13.2` | `>= 0.12.0` | Statistical figure formatting |
| **xgboost** | `Planned (v2.0+)` | `>= 2.0.0` | Planned for training phase (NOT EXECUTED YET) |

---

## 3. Data Lineage & Cryptographic Checksums

Setiap file dalam `EXP-BASE-v1.0` diverifikasi integritasnya melalui hash SHA-256:

| File Name | Record Count | SHA-256 Checksum Snippet |
| :--- | :---: | :--- |
| `matches_extended.csv` | 286 | `sha256:c9b3ae848884b0433e54b679b8898144b6a83688...` |
| `drafts_extended.csv` | 5,719 | `sha256:0395616f26317fb0e5bfbe945f340337b5f39e33...` |
| `hero_meta.csv` | 133 | `sha256:b462b49c7978cb539f400788647038eeb4a89965...` |
| `patch_changes.csv` | 148 | `sha256:6f3771be3fb1f4c194be4ea0c3aa803ec296b026...` |
| `meta_snapshots.csv` | 196 | `sha256:24587a1a5bada3ead4a20684f509e5eeff7bc4d6...` |
| `ranked_meta_extended.csv` | 134 | `sha256:092f633b1f2fe497ef05dc7eb79b5c399b66bb9a...` |
| `candidate_features.csv` | 286 | `sha256:79e1efc4afcd9b4dc622e03239a5ee06821213f5...` |

---

## 4. Pipeline Execution Script Inventory

Proses eksperimen dikendalikan oleh skrip deterministik bernomor urut:
- `scripts/24_dataset_lock.py` (v1.0)
- `scripts/25_decision_time_features.py` (v1.0)
- `scripts/26_leakage_matrix.py` (v1.0)
- `scripts/27_temporal_split.py` (v1.0)
- `scripts/28_patch_holdout.py` (v1.0)
- `scripts/29_feature_reduction_plan.py` (v1.0)
- `scripts/30_baseline_protocol.py` (v1.0)
- `scripts/31_meta_availability_protocol.py` (v1.0)
- `scripts/32_rag_evaluation_protocol.py` (v1.0)
- `scripts/33_pretraining_gate.py` (v1.0)

Semua skrip mematuhi aturan strict deterministic logging tanpa random seed acak yang tidak terkontrol.
