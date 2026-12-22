# MLBB Research: Data Leakage Prevention & Audit Report

**Audit Generated**: `2026-09-03T07:36:06.551299+00:00`  
**Research Topic**: Dynamic Meta-Aware AI Coach for Mobile Legends: Bang Bang  

---

## 1. Executive Summary

Dalam pemodelan machine learning pertandingan esports dan sistem rekomendasi real-time, **Data Leakage** merupakan ancaman validitas saintifik nomor satu. Kebocoran dapat menghasilkan akurasi prediksi semu (*artificially inflated metrics*) yang runtuh seketika saat diuji di lingkungan nyata.

Audit ini mengklasifikasikan seluruh atribut ke dalam batas keputusan (*decision-time boundary*):
- **Allowed at Decision Time**: `64` features / inputs.
- **Strictly Prohibited (Target/Post-Match)**: `8` attributes.
- **Conditional / In-Sample Risks**: `6` derived features.
- **Temporal / Look-ahead Risks**: `2` critical scenarios identified.

---

## 2. Strictly Prohibited at Decision Time (Post-Match Leakage)

| Attribute Name | Leakage Category | Scientific Rationale |
| :--- | :--- | :--- |
| `series_score` | Target / Post-Match Leakage | Hanya diketahui setelah nexus hancur dan match berakhir. HARUS dieksklusikan dari input X. |
| `duration_seconds` | Target / Post-Match Leakage | Hanya diketahui setelah nexus hancur dan match berakhir. HARUS dieksklusikan dari input X. |
| `duration_str` | Target / Post-Match Leakage | Hanya diketahui setelah nexus hancur dan match berakhir. HARUS dieksklusikan dari input X. |
| `winner_team_id` | Target / Post-Match Leakage | Hanya diketahui setelah nexus hancur dan match berakhir. HARUS dieksklusikan dari input X. |
| `winner_team_name` | Target / Post-Match Leakage | Hanya diketahui setelah nexus hancur dan match berakhir. HARUS dieksklusikan dari input X. |
| `winner_side` | Target / Post-Match Leakage | Hanya diketahui setelah nexus hancur dan match berakhir. HARUS dieksklusikan dari input X. |
| `is_blue_win` | Target / Post-Match Leakage | Hanya diketahui setelah nexus hancur dan match berakhir. HARUS dieksklusikan dari input X. |
| `vod_url` | Target / Post-Match Leakage | Hanya diketahui setelah nexus hancur dan match berakhir. HARUS dieksklusikan dari input X. |

> [!CAUTION]
> Kolom-kolom di atas **DILARANG KERAS** masuk ke dalam feature matrix `X` saat melatih model XGBoost. Kolom `is_blue_win` adalah satu-satunya kolom target `y`.

---

## 3. In-Sample Target Encoding & Aggregation Risks

Beberapa fitur meta hero diturunkan dari agregasi pertandingan di turnamen yang sama:

| Feature Name | Risk Description | Protocol Pencegahan (Mitigation) |
| :--- | :--- | :--- |
| `blue_avg_pro_wr` | Fitur ini dihitung dari 57 match M5 itu sendiri. Jika match yang diprediksi diikutsertakan dalam penghitungan rata-rata winrate hero, terjadi information leakage. | **SOLUSI: Gunakan Expanding Window, Out-of-Fold Target Encoding, atau historical baseline sebelum turnamen M5.** |
| `red_avg_pro_wr` | Fitur ini dihitung dari 57 match M5 itu sendiri. Jika match yang diprediksi diikutsertakan dalam penghitungan rata-rata winrate hero, terjadi information leakage. | **SOLUSI: Gunakan Expanding Window, Out-of-Fold Target Encoding, atau historical baseline sebelum turnamen M5.** |
| `diff_avg_pro_wr` | Fitur ini dihitung dari 57 match M5 itu sendiri. Jika match yang diprediksi diikutsertakan dalam penghitungan rata-rata winrate hero, terjadi information leakage. | **SOLUSI: Gunakan Expanding Window, Out-of-Fold Target Encoding, atau historical baseline sebelum turnamen M5.** |
| `blue_counter_hits` | Matrix counter hero dibangun dari statistik head-to-head yang mencakup pertandingan turnamen yang sedang diuji. | **SOLUSI: Bangun counter matrix secara retrospektif hanya dari match historis t-1.** |
| `red_counter_hits` | Matrix counter hero dibangun dari statistik head-to-head yang mencakup pertandingan turnamen yang sedang diuji. | **SOLUSI: Bangun counter matrix secara retrospektif hanya dari match historis t-1.** |
| `net_counter_advantage` | Matrix counter hero dibangun dari statistik head-to-head yang mencakup pertandingan turnamen yang sedang diuji. | **SOLUSI: Bangun counter matrix secara retrospektif hanya dari match historis t-1.** |

> [!IMPORTANT]
> Jika `blue_avg_pro_wr` dihitung dari seluruh 57 match dan kemudian digunakan memprediksi match ke-10 di fold validasi, maka hasil match ke-10 telah bocor ke dalam fitur hero. Untuk eksperimen final, implementasikan **Out-of-Fold (OOF)** target encoding atau **Expanding Window**.

---

## 4. Temporal / Look-Ahead Leakage (Multi-Patch Horizon)

### Skenario 1: Memprediksi Match M5 (Patch 1.8.44, Des 2023) menggunakan Tier List Advisor (Patch 2.1.88, Agu 2026)
- **Tingkat Risiko**: `CRITICAL_TEMPORAL_LEAKAGE`
- **Dampak Penjelasan**: Hero seperti Hirara, Belerick, atau Selena berada di Tier S pada Patch 2.1.88 karena update di masa depan. Menggunakan meta 2.1.88 untuk memprediksi pertandingan tahun 2023 adalah kebocoran kronologis.
- **Protokol Mitigasi**: Pada evaluasi historis M5, gunakan hanya snapshot dan patch notes yang rilis sebelum 9 Desember 2023 (Patch 1.8.44).

### Skenario 2: Dynamic RAG Context Retrieval menggunakan Patch 2.1.95 untuk Match Patch 1.8.44
- **Tingkat Risiko**: `TEMPORAL_RAG_LEAKAGE`
- **Dampak Penjelasan**: LLM Coach akan memberikan alasan yang anarkronis jika mengambil dokumen revamp Kaja (Agu 2026) ketika menganalisis match M5 (Des 2023).
- **Protokol Mitigasi**: Filter dokumen RAG berdasarkan metadata `patch <= match.patch` dan `date <= match.date`.


---

## 5. Allowed Features at Decision Time (Clean Decision Boundary)

Fitur-fitur berikut terbukti aman (*leak-free*) untuk dikonsumsi oleh model saat fase draft:

| Category | Features Included | Source Knowledge |
| :--- | :--- | :--- |
| **Draft Composition** | `blue_has_tank`, `red_has_mage`, `blue_distinct_role_count`, `duplicate_roles`, dll. | State layar pick/ban |
| **Static Hero Knowledge** | `base_hp`, `base_physical_attack`, `damage_type`, `resource_type` | Build Analyser specification |
| **Pre-Match Patch Notes** | `blue_buffed_count`, `red_nerfed_count`, `diff_buffed_count` | Patch notes aktif rilis $t \le t_{match}$ |
| **Historical Meta Tiers** | `blue_tier_s_count`, `diff_tier_s_a_count` | Tier list yang rilis sebelum tanggal match |

---

## 6. Engineering Recommendation

1. **Feature Separation**: Simpan fitur bersih (*leakage-free candidate set*) terpisah dari metadata log pertandingan.
2. **Strict Chronological Splitting**: Evaluasi model XGBoost wajib menggunakan split berbasis waktu (misal Match 1-40 Train, Match 41-57 Test), bukan random shuffle K-Fold.
3. **RAG Timestamp Filtering**: Mesin RAG wajib menerapkan metadata filter `release_date <= match_date` untuk menjaga keaslian bukti historis.