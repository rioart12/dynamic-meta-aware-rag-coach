import sys
from pathlib import Path

# Enforce project root in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

"""Page 5: Academic Methodology, Limitations, and Citations
"""

import streamlit as st

st.set_page_config(page_title="About | MLBB AI Coach", page_icon="ℹ️", layout="wide")

st.title("ℹ️ About & Research Methodology")
st.caption("Academic Documentation · Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang")

st.markdown("""
### 📖 Gambaran Proyek Penelitian
Proyek penelitian ini berjudul:
> **“Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics.”**

Tujuan utama riset adalah mengatasi masalah **obsolescence (keusangan pengetahuan)** dan **temporal leakage (kebocoran informasi masa depan)** yang kerap terjadi ketika Large Language Models (LLM) dan model Machine Learning diterapkan pada lingkungan esports dinamis (*game patch updates* berkelanjutan).

---

### 🔬 Metodologi dan Batasan Sistem (*Limitations*)

1. **Batasan Sumber Data (Esports Domain Scope)**:
   - Data turnamen bersumber dari kompetisi resmi MPL Indonesia (Season 12–14) dan Kejuaraan Dunia M-Series (M4, M5) melalui dokumentasi Liquipedia dan catatan API publik.
   - Analisis draf difokuskan pada format turnamen kompetitif 5v5 Tournament Mode (Draft Pick & Ban).

2. **Batasan Komputasi & Inferensi Model**:
   - Model LLM yang dievaluasi adalah model sumber terbuka parameter menengah: `Qwen/Qwen2.5-1.5B-Instruct`.
   - Inferensi di perangkat lokal tanpa GPU diskrit berjalan pada mode CPU (lebih lambat).
   - Pada kondisi di mana bobot neural network belum diunduh, sistem tetap menyediakan representasi fakta terverifikasi (*Grounded Evidence Context Pack*) langsung dari korpus turnamen.

3. **Integritas Ilmiah (Anti-Fabrikasi)**:
   - Sistem **tidak pernah mengarang** skor probabilitas kemenangan, dokumen bukti, atau metrik evaluasi.
   - Jika dokumen bukti pada patch yang diminta tidak tersedia, model secara jujur mengekspresikan ketidakpastian (*calibrated uncertainty*).

---

### 📑 Format Sitasi Penelitian

Jika Anda menggunakan prototipe atau dataset penelitian ini dalam karya ilmiah, silakan rujuk sebagai berikut:

```bibtex
@misc{mlbb_ai_coach_2026,
  author = {Muhammad Rio R. and Research Team},
  title = {Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics},
  year = {2026},
  publisher = {GitHub / Kaggle},
  howpublished = {\\url{https://github.com/}},
  note = {Experiments E01-E08 Research Prototype}
}
```
""")
