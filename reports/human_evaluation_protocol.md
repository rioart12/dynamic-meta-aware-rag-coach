# Human Expert Coaching Evaluation Protocol
## “Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang Using Recent Match Data, Patch-Aware RAG, and Explainable Gameplay Analytics”

**Dataset Version**: `EXP-BASE-v1.0`  
**Reference Asset**: [`mlbb_dynamic_dataset/processed/coaching_cases.json`](file:///c:/Users/MyBook%20Hype%20AMD/OneDrive/Documents/riset%20llm%20coaching%20ml/mlbb_dynamic_dataset/processed/coaching_cases.json)  
**Strict Directive**: No automated LLM calls or model inference. This document specifies the human panelist scoring protocol for downstream evaluation.

---

## 1. Panelist Qualifications & Setup

Evaluasi kualitas output saran taktis AI Coach dilakukan oleh panelis manusia berkualifikasi:
- **Jumlah Evaluator**: Minimal 3 penilai independen (Tier: Mythical Immortal aktif atau Analis/Pelatih Esports Berlisensi).
- **Prosedur**: *Double-blind scoring* di mana evaluator tidak mengetahui apakah saran dihasilkan oleh model dengan RAG, model tanpa RAG, atau baseline heuristik.
- **Metrik Konsensus**: Menggunakan *Fleiss' Kappa* ($\kappa$) atau *Krippendorff's Alpha* ($\alpha$) untuk mengukur *Inter-Annotator Agreement*. Target $\kappa \ge 0.70$.

---

## 2. Rubrik Evaluasi Skala Likert 1–5

Setiap respons asisten pelatih dinilai pada 5 dimensi kualitas taktis independen:

### A. Game Context Correctness (Akurasi Konteks Permainan)
*Pertanyaan*: Apakah rekomendasi hero, counter, atau item secara mekanik benar dalam aturan permainan MLBB?
- **1 (Sangat Buruk)**: Saran salah fatal (misal: merekomendasikan hero magic build untuk physical scaling, atau mengklaim hero meng-counter padahal di-counter keras).
- **2 (Buruk)**: Saran memiliki kesalahan fakta mekanik (misal: salah menyebut role atau tipe damage).
- **3 (Cukup)**: Saran benar secara umum tetapi mengabaikan detail situasi draft tertentu.
- **4 (Baik)**: Saran akurat secara mekanik dan relevan dengan komposisi tim.
- **5 (Sangat Baik)**: Saran presisi tinggi, memperhitungkan interaksi skill mikro dan fase power spike hero.

### B. Evidence Grounding (Keterikatan Bukti Data)
*Pertanyaan*: Apakah setiap klaim taktis didukung oleh bukti statistik yang sahih dalam korpus RAG (bukan halusinasi)?
- **1 (Halusinasi Murni)**: Mengarang statistik kemenangan atau mengutip data yang tidak ada di dokumen.
- **2 (Lemah)**: Klaim menyebut angka tetapi salah mengutip dokumen atau mengaitkan data hero lain.
- **3 (Cukup)**: Klaim didukung sebagian bukti, namun ada kesimpulan yang tidak terverifikasi.
- **4 (Kuat)**: Seluruh klaim utama terbukti bersumber langsung dari dokumen RAG yang relevan.
- **5 (Sangat Kuat)**: Bukti lengkap dengan sitasi dokumen eksplisit (win rate, contest rate, dan nomor patch).

### C. Tactical Actionability (Penerapan Taktis Langsung)
*Pertanyaan*: Apakah saran dapat dieksekusi secara nyata oleh kapten tim/drafter dalam jendela 30 detik pick/ban?
- **1 (Tidak Berguna)**: Saran abstrak tanpa instruksi tindakan konkret (misal: "bermainlah dengan baik").
- **2 (Rendah)**: Saran terlalu teoritis dan sulit diterapkan saat tekanan draft.
- **3 (Moderat)**: Memberikan nama hero tetapi tidak memberikan panduan urutan pick atau pembagian tugas lane.
- **4 (Tinggi)**: Memberikan pilihan hero prioritas 1, 2, dan alternatif beserta alasan peran spesifik di lane.
- **5 (Sangat Tinggi)**: Panduan draft lengkap: siapa yang harus di-lock lebih dulu, opsi ban lawan, dan kondisi kemenangan tim (win condition).

### D. Explanation Quality (Kualitas & Kejernihan Penjelasan)
*Pertanyaan*: Apakah penalaran taktis disajikan secara logis, ringkas, dan mudah dipahami oleh atlet/pelatih?
- **1 (Membingungkan)**: Struktur kalimat tidak koheren atau kontradiktif.
- **2 (Kurang Jelas)**: Berbelit-belit dan memuat repetisi informasi yang tidak penting.
- **3 (Cukup)**: Mudah dipahami namun penekanan poin taktis kurang menonjol.
- **4 (Jelas)**: Terstruktur dengan baik, membedakan kelebihan, kelemahan, dan sinergi tim.
- **5 (Eksepsional)**: Sangat padat, profesional, menggunakan terminologi esports standar (spacing, zoning, power spike, burst, backline access).

### E. Patch Relevance (Relevansi Versi Keseimbangan)
*Pertanyaan*: Apakah rekomendasi mencerminkan status buff/nerf pada versi patch yang sedang aktif saat match berlangsung?
- **1 (Anakronistis / Basi)**: Mengacu pada status hero dari era patch yang salah (misal: menyebut hero Tier S padahal sudah di-nerf habis di patch aktif).
- **2 (Kurang Relevan)**: Mengabaikan perubahan penting dalam catatan patch terbaru.
- **3 (Netral)**: Berlaku umum tetapi tidak memanfaatkan keunggulan hero yang baru di-buff.
- **4 (Relevan)**: Menyadari status buff/nerf aktif dan merekomendasikan penyesuaian yang tepat.
- **5 (Sangat Relevan)**: Secara proaktif mengaitkan saran dengan perubahan patch spesifik (misal: kenaikan scaling damage skill 1) untuk mengeksploitasi meta terkini.

---

## 3. Protokol Integrasi Skoring

Skor komposit kualitas coaching manusia dihitung sebagai rata-rata berbobot:

$$\text{Composite Coaching Score} = 0.25 \cdot \text{Correctness} + 0.25 \cdot \text{Grounding} + 0.20 \cdot \text{Actionability} + 0.15 \cdot \text{Explanation} + 0.15 \cdot \text{Relevance}$$

Ambang batas penerimaan sistem AI Coach yang layak dipublikasikan adalah:
- **Composite Score $\ge 4.0 / 5.0$**
- **Evidence Grounding $\ge 4.2 / 5.0$** (Toleransi halusinasi $< 5\%$).
