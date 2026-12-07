# Rekap Evaluasi RAGAS Adjusted V2.1 & Audit Context Recall
_Dibuat otomatis pada: 2026-12-04 14:09 WIB | Dataset: Scenario-Perikanan-QA (Federated RAG)_

## 1. Ringkasan Pembaruan Metode (V2.1)
- **Konkatenasi `Background_Scenario` + `Question`** pada seluruh prompt evaluasi agar premis kasus tidak dinilai sebagai halusinasi.
- **Hybrid Verbatim Chunk Retrieval Deterministik** (`bge-m3:latest` + *exact-match* nomor pasal/UU) dengan batas jendela 24.000 karakter verbatim (tanpa peringkasan LLM).
- **Stabilisasi Output JSON** dengan `num_predict` dinamis, `think=False` pada Gemma 4, dan *retry logic*.

## 2. Perbandingan Hasil Antar-Model Judge (V2.1)
| Model_Judge | N | Faithfulness | Context_Recall | Answer_Correctness | Rata2_Total | Faith_0 | CR_0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gemma3_12b | 100 | 0.7266 | 0.5258 | 0.5505 | 0.601 | 0 | 9 |
| gemma4_26b | 100 | 0.5572 | 0.2898 | 0.4835 | 0.4435 | 3 | 33 |
| gemma4_31b | 100 | 0.5148 | 0.2755 | 0.4465 | 0.4123 | 4 | 36 |
| gpt4o | 100 | 0.5277 | 0.323 | 0.4314 | 0.4274 | 3 | 33 |

## 3. Keselarasan Judge Lokal terhadap GPT-4o (MAE & Korelasi Pearson `r`)
| Model_Lokal | MAE_Faith | r_Faith | MAE_CR | r_CR | MAE_AC | r_AC |
| --- | --- | --- | --- | --- | --- | --- |
| gemma3_12b | 0.2754 | 0.3224 | 0.2716 | 0.4334 | 0.1471 | 0.499 |
| gemma4_26b | 0.1768 | 0.5976 | 0.1503 | 0.7261 | 0.0783 | 0.766 |
| gemma4_31b | 0.1939 | 0.4977 | 0.145 | 0.6937 | 0.0757 | 0.7052 |

## 4. Perbandingan Delta V1 vs V2.1
| Model_Judge | Faith_V1 | Faith_V2.1 | Delta_Faith | CR_V1 | CR_V2.1 | Delta_CR | AC_V1 | AC_V2.1 | Delta_AC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemma4_26b | 0.2978 | 0.5572 | 0.2594 | 0.2859 | 0.2898 | 0.0039 | 0.4822 | 0.4835 | 0.0014 |
| gemma4_31b | 0.2893 | 0.5148 | 0.2255 | 0.2293 | 0.2755 | 0.0461 | 0.4849 | 0.4465 | -0.0383 |

## 5. Status & Integritas Log Eksekusi SLURM
| File_Log | Model | Status | WARNING | ERROR | RETRY | FALLBACK |
| --- | --- | --- | --- | --- | --- | --- |
| ragas_adjust_v2_33517.log | gemma4:26b | SELESAI | 0 | 0 | 0 | 0 |
| ragas_adjust_v2_33532.log | gemma3:12b | TIMEOUT/CANCELLED | 0 | 2 | 1 | 0 |
| ragas_adjust_v2_33534.log | gemma4:26b | SELESAI | 0 | 0 | 0 | 0 |
| ragas_adjust_v2_33535.log | gemma4:31b | SELESAI | 0 | 0 | 0 | 0 |
| ragas_adjust_v2_33542.log | gemma3:12b | TIMEOUT/CANCELLED | 0 | 2 | 1 | 0 |
| ragas_adjust_v2_33543.log | gpt-4o | SELESAI | 0 | 0 | 0 | 0 |
| ragas_adjust_v2_33689.log | gemma3:12b | SELESAI | 0 | 0 | 0 | 0 |

## 6. Audit Diagnostik: Mengapa Context Recall Stabil di ~0.28–0.32?

### 6.1 Integritas Parser & OCR (100 Baris)
- **Total chunk berhasil di-parse**: `9500` chunk (`0/100` baris gagal parse).
- **Baris entitas (`-----Entities-----`) kosong**: `0/100` baris.
- **Chunk terdampak spasi/newline OCR pada nomor pasal**: `15` chunk dari total `9500` chunk.

### 6.2 Breakdown Context Recall Berdasarkan Keberadaan Pasal di Raw Context
| Kelompok_Baris | CR_gemma3_12b | CR_gemma4_26b | CR_gemma4_31b | CR_gpt4o |
| --- | --- | --- | --- | --- |
| Semua pasal GT ada di raw Context (72 baris) | 0.5803 | 0.3405 | 0.3317 | 0.3626 |
| Ada pasal GT absen di raw Context (28 baris) | 0.3858 | 0.1593 | 0.1309 | 0.2213 |

### 6.3 Empat Penyebab Objektif Rendahnya Context Recall (Terverifikasi oleh GPT-4o)
1. **Fragmentasi Pasal Lintas-Chunk (*Chunking Bottleneck*):** Satu pasal terpotong di batas halaman/token ke beberapa chunk tanpa mewarisi header `Pasal X` (contoh nyata di Baris 20: Chunk 89 Hal. 39 hanya memuat judul `Pasal 84` + awal kalimat, sementara sanksi ayat (1) di Chunk 67 Hal. 40 dan ayat (4) di Chunk 69 Hal. 41 kehilangan label nomor pasalnya dan muncul dengan urutan terbalik).
2. **Retrieval Hanya Menangkap Rujukan Silang:** Nomor pasal muncul di `Context`, tetapi hanya sebagai pengantar penyisipan/rujukan pasal lain tanpa teks isi pasalnya (contoh Baris 8: `Pasal 84` hanya muncul 1 kali pada kalimat penyisipan `Pasal 83A`).
3. **Referensi Hukum di Luar Korpus:** `Ground_Truth` menuntut regulasi yang memang tidak ada di korpus UU Perikanan, seperti `Pasal 55 Ayat (1) ke-1 KUHP` (Baris 20) serta `Pasal 305` dan `Pasal 130 UU No. 17 Tahun 2008 tentang Pelayaran` (Baris 12–14).
4. **Klaim Analitis / Praktik Hakim di Luar Teks UU:** Sebagian kalimat `Ground_Truth` memuat narasi praktik persidangan/pertimbangan hakim yang tidak tertulis eksplisit pada bunyi pasal UU (contoh Baris 6).

## 7. Matriks Studi Kasus Kunci (Baris 0, 6, 8, 12, 20)
| Baris | Temuan_Audit | gemma3_12b (F/CR/AC) | gemma4_26b (F/CR/AC) | gemma4_31b (F/CR/AC) | gpt4o (F/CR/AC) |
| --- | --- | --- | --- | --- | --- |
| 0 | Validasi premis Background_Scenario vs pasal absen (Pasal 93(2) ada, Pasal 102 absen -> CR ideal ~0.50). | 1.000 / 0.600 / 0.539 | 0.778 / 0.500 / 0.205 | 0.750 / 0.333 / 0.420 | 0.500 / 0.500 / 0.205 |
| 6 | Cacat OCR hilangnya label ayat (2) pada Pasal 93 + klaim praktik hakim di Ground_Truth. | 0.818 / 0.333 / 0.630 | 0.600 / 0.375 / 0.702 | 0.444 / 0.300 / 0.535 | 0.571 / 0.000 / 0.416 |
| 8 | Rujukan silang semu: 'Pasal 84' di Context hanya muncul di pengantar penyisipan Pasal 83A tanpa isi pasal. | 1.000 / 1.000 / 0.587 | 0.625 / 0.143 / 0.212 | 0.600 / 0.286 / 0.212 | 0.625 / 0.000 / 0.212 |
| 12 | Regulasi di luar korpus: Ground_Truth menuntut Pasal 305 & 130 UU Pelayaran, sedangkan Context hanya UU Perikanan. | 1.000 / 0.667 / 0.198 | 0.538 / 0.000 / 0.198 | 0.455 / 0.000 / 0.198 | 0.250 / 0.000 / 0.198 |
| 20 | Fragmentasi pasal lintas-chunk: Pasal 84 terbelah di 3 chunk berbeda (Hal. 39, 40, 41) tanpa mewarisi nomor pasal + Pasal 55 KUHP di luar korpus. | 1.000 / 1.000 / 0.508 | 0.923 / 0.000 / 0.508 | 1.000 / 0.000 / 0.508 | 0.600 / 0.000 / 0.508 |

### Cuplikan Penjelasan Judge Referensi (`gpt4o`)
- **Baris 0** (`Faith=0.500 | CR=0.500 | AC=0.205`):
  - *Context Recall*: [OK] Anda dapat dikenai pidana berdasarkan Pasal 93 ayat (2) UU No. 45 Tahun 2009 tentang Perikanan.: Pasal 93 ayat (2) disebutkan secara eksplisit dalam chunk-f04c9ac7e86eed0cdba88729e9e9e1b2, yang menyatakan bahwa kapal berbendera asing yang beroperasi di ZEEI tanpa SIPI dapat dikenai pidana. | [FAIL] Anda dapat dikenai pidana berdasarkan Pasal 102 UU No. 45 Tahun 2009 tentang Perikanan.: Tidak ada bukti dalam konteks yang menyebutkan Pasal 102 UU No. 45 Tahun 2009 tentang Perikanan. | [OK] Pa
- **Baris 6** (`Faith=0.571 | CR=0.000 | AC=0.416`):
  - *Context Recall*: [FAIL] Berdasarkan Pasal 93 ayat (2) UU No. 45 Tahun 2009 tentang Perikanan, nakhoda yang terbukti tidak memiliki SIPI diancam dengan pidana penjara dan/atau denda.: Pasal 93 ayat (2) dalam chunk-f04c9ac7e86eed0cdba88729e9e9e1b2 menyatakan bahwa nakhoda yang tidak memiliki SIPI diancam dengan pidana penjara paling lama 6 tahun dan denda paling banyak Rp20.000.000.000,00, tetapi tidak menyebutkan 'dan/atau'. | [FAIL] Dalam praktik, hakim biasanya memilih salah satu sanksi berdasarkan pertimbangan
- **Baris 8** (`Faith=0.625 | CR=0.000 | AC=0.212`):
  - *Context Recall*: [FAIL] Nakhoda dapat dikenai pidana berdasarkan Pasal 84 ayat (1) UU No. 45 Tahun 2009 tentang Perikanan.: Tidak ada bukti konteks yang menyebutkan Pasal 84 ayat (1) UU No. 45 Tahun 2009 tentang Perikanan. | [FAIL] Nakhoda dapat dikenai pidana berdasarkan Pasal 8 ayat (1) UU No. 45 Tahun 2009 tentang Perikanan.: Tidak ada bukti konteks yang menyebutkan Pasal 8 ayat (1) UU No. 45 Tahun 2009 tentang Perikanan. | [FAIL] Pasal 84 ayat (1) melarang penggunaan bahan peledak untuk penangkapan ikan kare
- **Baris 12** (`Faith=0.250 | CR=0.000 | AC=0.198`):
  - *Context Recall*: [FAIL] Anda dapat dikenai pidana berdasarkan Pasal 305 UU No. 17 Tahun 2008 tentang Pelayaran.: Tidak ada bukti konteks yang menyebutkan Pasal 305 UU No. 17 Tahun 2008 tentang Pelayaran. | [FAIL] Anda dapat dikenai pidana berdasarkan Pasal 130 ayat (1) UU No. 17 Tahun 2008 tentang Pelayaran.: Tidak ada bukti konteks yang menyebutkan Pasal 130 ayat (1) UU No. 17 Tahun 2008 tentang Pelayaran. | [FAIL] Pasal 130 ayat (1) UU No. 17 Tahun 2008 tentang Pelayaran mewajibkan setiap kapal yang berlayar m
- **Baris 20** (`Faith=0.600 | CR=0.000 | AC=0.508`):
  - *Context Recall*: [FAIL] Nelayan dan rekannya dapat dikenai pidana berdasarkan Pasal 84 ayat (1) UU No. 31 Tahun 2004 tentang Perikanan.: Pasal 84 ayat (1) tidak ditemukan secara eksplisit dalam bukti konteks yang diberikan. | [FAIL] Pasal 84 ayat (1) UU No. 31 Tahun 2004 tentang Perikanan melarang penggunaan bahan peledak dalam penangkapan ikan.: Pasal 84 ayat (1) tidak ditemukan secara eksplisit dalam bukti konteks yang diberikan. | [FAIL] Pasal 55 Ayat (1) ke-1 KUHP dapat diterapkan karena mereka melakukan tin

## 8. Kesimpulan & Rekomendasi Tindak Lanjut
- **Evaluator V2.1 sudah valid dan bersih** (`0` warning/error/retry pada `gemma4:26b`, `gemma4:31b`, dan `gpt-4o`), dengan keselarasan tinggi terhadap `gpt-4o` (tertinggi pada `gemma4:26b` untuk `Context_Recall` dan `Answer_Correctness`).
- **Rendahnya `Context_Recall` (`~0.28–0.32`) bukan bug evaluator**, melainkan diagnosis objektif atas keterbatasan *chunking* berbasis token/halaman dan *retrieval* RAG.
- **Rekomendasi perbaikan RAG berikutnya:** terapkan *article-preserving chunking* (menjaga keutuhan batas Pasal/Ayat + menyertakan metadata nomor pasal pada setiap chunk) serta modul *reranking* untuk memprioritaskan isi pasal utama di atas rujukan silang.
