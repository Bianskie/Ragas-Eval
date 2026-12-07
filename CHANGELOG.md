# Changelog — Evaluasi RAGAS Scenario-Perikanan-QA

Dokumen ini mencatat seluruh riwayat perubahan (*version log*) dari awal hingga versi final, lengkap dengan **temuan masalah** pada tiap versi dan **solusi yang diterapkan** untuk menanggulanginya.

---

## Ringkasan Evolusi Versi

| Versi | Nama / Folder | Fokus Utama | Status |
| :--- | :--- | :--- | :--- |
| **v1.0.0** | Default (Initial Commit `4645643`) | Implementasi awal evaluator RAGAS + reasoning untuk 3 model judge (GPT-4o, Gemma4:26B, Gemma4:31B). | Baseline Awal |
| **v2.0.0** | Adjust 1 / V1 (`adjust/`) | Map-Reduce Evidence Verification (≤ 25K char), Unified Embedding `bge-m3:latest`, kalibrasi prompt ketat, & `num_ctx=16384`. | Perbaikan Tahap 1 |
| **v2.1.0** | Adjust 2 / V2.1 (`adjust2/`) | Context-Budgeting Hybrid Verbatim (24K char deterministik), penggabungan `Background_Scenario` + `Question`, prompt sadar OCR/lintas-chunk, stabilisasi JSON dinamis, & audit rekap otomatis. | **Final & Terkalibrasi** |
| **v2.1.1** | Penataan Workspace | Pemisahan folder `adjust/` & `adjust2/`, kompatibilitas path lokal vs HPC, serta dokumentasi `README.md` & `CHANGELOG.md`. | Terbaru |

---

## [v2.1.1] — Penataan Workspace & Dokumentasi Lengkap (Desember 2026)

### Perubahan
- Merapikan seluruh file versi Adjust V1 ke folder `adjust/`:
  - `adjust/run_ragas_eval_adjust.py`
  - `adjust/run_ragas_adjust.sbatch` (ditambah deteksi path otomatis untuk workspace lokal & HPC)
  - `adjust/README_ADJUST.md`
  - `adjust/ragas_adjust_update.b64`
- Menambahkan seluruh pipeline versi Adjust V2.1 ke folder `adjust2/`:
  - `adjust2/run_ragas_eval_adjust_v2.py`
  - `adjust2/run_ragas_adjust_v2.sbatch`
  - `adjust2/buat_rekap.py` (mendukung pembacaan hasil baik dari `hasil/hasil_adjust_v2/` di HPC maupun `output/adjustment_output_v2/` di lokal)
- Mempertahankan `run_ragas_eval.py` di direktori root tanpa diubah.
- Menambahkan dokumentasi menyeluruh di `README.md` (termasuk pemetaan pemenuhan Tugas Khusus Pabian PDF Bagian 2 & 3) dan `CHANGELOG.md`.

---

## [v2.1.0] — Adjust 2 / V2.1: Hybrid Verbatim Context-Budgeting, BG+Q, & Stabilisasi JSON (`adjust2/`)

### Temuan Masalah dari Versi Sebelumnya (v2.0.0 / Adjust V1)
1. **Map-Reduce berbasis ringkasan LLM lambat & tidak konsisten antar-judge:**
   Setiap baris konteks panjang (~152.000 karakter) membutuhkan banyak panggilan LLM untuk tahap *Map* (meringkas tiap potongan), sehingga rawan *timeout* di SLURM HPC. Selain itu, hasil ringkasan tiap model judge berbeda-beda (tidak deterministik) dan kadang menghilangkan detail angka/pasal asli.
2. **Premis skenario (`Background_Scenario`) dianggap halusinasi:**
   Karena kolom `Background_Scenario` belum digabungkan dengan `Question`, ketika jawaban sistem mengulang fakta kejadian/lokasi/pelaku dari skenario kasus, judge menganggapnya tidak ada di konteks hukum dan menurunkan skor *Faithfulness*. Hal ini juga belum sepenuhnya memenuhi instruksi PDF Tugas Bagian 2 (penggabungan `Background_Scenario + Question`).
3. **Penilaian terlalu kaku terhadap cacat OCR & rujukan lintas-chunk:**
   - Pada dokumen UU hasil OCR, nomor ayat seperti `(1)` atau `(2)` sering terpotong/hilang meskipun isi pasal dan ancaman sanksinya cocok.
   - Judul/nomor UU (misalnya *UU No. 45 Tahun 2009*) sering hanya muncul di bagian `ENTITIES` atau chunk lain, tidak diulang di setiap potongan pasal. Judge di V1 sering langsung memberi skor `0`.
4. **Output JSON terpotong (*Truncated JSON*) saat klaim banyak:**
   Batas `num_predict=2048` terkadang tidak cukup panjang untuk menghasilkan JSON lengkap pada baris yang memiliki banyak pernyataan, memicu kegagalan *JSON parsing*.

### Solusi & Perubahan yang Diterapkan di v2.1.0
1. **Context-Budgeting dengan *Hybrid Verbatim Chunk Retrieval* Deterministik (Pengganti Map-Reduce LLM):**
   - Memisahkan blok `-----Entities-----` dan `-----Sources-----` lalu memecah chunk verbatim di batas `chunk-<hash>,doc-<hash>` tanpa peringkasan LLM.
   - Memilih potongan teks asli (*verbatim*) secara otomatis hingga batas ketat **24.000 karakter** (`num_ctx=16384`) berdasarkan 3 tingkat prioritas:
     - **Tier 1 (maks. 12 chunk):** *Exact-match* nomor **Pasal** yang muncul di pertanyaan/klaim.
     - **Tier 2 (maks. 2 chunk):** *Exact-match* nomor & tahun **Undang-Undang**.
     - **Tier 3 (sisa kuota hingga 16 chunk):** *Dense cosine similarity* menggunakan embedding seragam **`bge-m3:latest`** (dengan *fallback* leksikal otomatis jika embedding gagal), ditambah maks. 6 entitas relevan (`<= 1.800` karakter).
   - **Dampak:** Jauh lebih cepat, 100% seragam (semua model judge membaca potongan teks asli yang persis sama), dan memenuhi penuh syarat **Tugas Bagian 3 (RAGAS dengan *context-budgeting*)**.
2. **Penggabungan `Background_Scenario` + `Question` (`combined_question`):**
   - Menggabungkan `Background_Scenario` dan `Question` menjadi satu teks terstruktur lalu mengirimkannya ke seluruh tahap: pemecahan pernyataan (*Answer* & *Ground Truth*), retrieval bukti, NLI *Faithfulness*, NLI *Context Recall*, *Answer Correctness*, dan pencatatan kolom `question` di CSV keluaran.
3. **Kalibrasi Prompt V2.1 (Sadar OCR, Lintas-Chunk, & Premis Skenario):**
   - Memperketat `GT_STATEMENT_GENERATOR_PROMPT` agar seluruh kalimat dan nomor pasal/sanksi di *Ground Truth* tercakup tanpa ada yang terlewat.
   - Memperbarui `FAITHFULNESS_NLI_PROMPT` agar premis fakta kejadian dari `Background_Scenario` bernilai `1`, sementara setiap klaim pasal/hukum/sanksi tetap wajib didukung eksplisit oleh konteks.
   - Memperbarui `FAITHFULNESS_NLI_PROMPT` & `CONTEXT_RECALL_NLI_PROMPT` agar mengakui rujukan nomor UU lintas-chunk/ENTITIES dan tetap menerima kecocokan pasal bila label ayat terpotong cacat OCR (selama pasal induk, subjek, dan sanksi cocok eksplisit).
4. **Stabilisasi JSON Dinamis pada `call_llm_json()`:**
   - Menaikkan `num_predict` default dari `2048` menjadi `4096`.
   - Menambahkan mekanisme *dynamic retry*: jika gagal karena error JSON, `current_predict` otomatis ditambah `+2048` (maks. `8192`) dan `temperature` dinaikkan bertahap (`0.0 → 0.1 → 0.2 → 0.3`).
5. **Skrip SLURM V2.1 (`run_ragas_adjust_v2.sbatch`) & Rekap Audit Otomatis (`buat_rekap.py`):**
   - Mengarahkan output HPC ke `hasil/hasil_adjust_v2/` dengan suffix `_adjusted_v2` dan budget `24000` karakter.
   - Menambahkan `buat_rekap.py` untuk menghasilkan laporan otomatis (`REKAP_EVALUASI_RAGAS_V2_1.md` & `.xlsx`/`.csv`) berisi: ringkasan skor V2.1, keselarasan judge lokal vs `GPT-4o` (MAE & Pearson `r`), perbandingan delta V1 vs V2.1, audit log SLURM, serta pembuktian diagnostik **4 penyebab objektif rendahnya *Context Recall* (`~0.28–0.32`)**:
     1. *Fragmentasi pasal lintas-chunk* (pasal terpotong antar halaman tanpa mewarisi nomor pasal).
     2. *Rujukan silang semu* (nomor pasal hanya muncul di kalimat penyisipan pasal lain tanpa teks isinya).
     3. *Referensi hukum di luar korpus* (misal KUHP dan UU Pelayaran yang tidak ada di korpus UU Perikanan).
     4. *Klaim analitis/praktik hakim* pada *Ground Truth* yang tidak tertulis eksplisit di teks UU.

---

## [v2.0.0] — Adjust 1 / V1: Map-Reduce Evidence Verification & Unified BGE-M3 (`adjust/`)

### Temuan Masalah dari Versi Sebelumnya (v1.0.0 / Default)
1. **Pemotongan Tengah Konteks (*Hard Truncation*):**
   Konteks Federated RAG memiliki panjang hingga **~152.000 karakter** per baris. Versi default memotong konteks di batas 80.000 karakter (mengambil 70% awal + 30% akhir) sehingga pasal-pasal penting di bagian tengah hilang sebelum dibaca judge.
2. **Alat Ukur Embedding Tidak Seragam:**
   Pada perhitungan *Answer Correctness* (komponen *semantic similarity* 25%), `GPT-4o` memakai `text-embedding-3-small` (OpenAI), sedangkan model Ollama memakai `bge-m3:latest`. Perbedaan ruang vektor ini membuat perbandingan antar-judge tidak setara (*apple-to-apple*).
3. **Prompt Penilaian Longgar & Risiko Halusinasi Sitasi:**
   Belum ada pemisahan ekstraksi klaim atomik pada *Context Recall*, aturan larangan asumsi implisit belum ketat, dan tidak ada validasi apakah `chunk_id` yang disebut evaluator benar-benar ada di konteks.
4. **Efek *Lost in the Middle* & Beban VRAM:**
   Penggunaan `num_ctx=32768` dengan satu prompt raksasa membuat fokus atensi LLM menurun, rawan *noise* lintas UU, dan membebani VRAM GPU A100.

### Solusi & Perubahan yang Diterapkan di v2.0.0
1. **Arsitektur *Evidence Map → Final Reduce*:**
   - Memisahkan `-----Entities-----` dan `-----Sources-----`, memecah `Sources` tepat di batas `chunk-<hash>,doc-<hash>` menjadi potongan `<= 25.000` karakter (`--batch-chars 25000`) dengan tumpang tindih 1 chunk (`--overlap-chunks 1`).
   - Tahap **MAP** menyisir 100% potongan untuk mengekstrak bukti relevan; tahap **REDUCE** menggabungkan bukti bersih untuk penilaian akhir lintas-pasal (*multi-hop*).
2. **Validasi Anti-Halusinasi `chunk_id`:**
   Setiap `chunk_id` hasil ekstraksi diverifikasi keberadaannya di `raw_context` (jika tidak eksis diganti penanda `BATCH_<idx>`) disertai deduplikasi bukti.
3. **Standardisasi Embedding + *Preflight Check*:**
   Menyeragamkan seluruh 4 model judge (**termasuk `GPT-4o`**) untuk menggunakan `--embed-provider ollama --embed-model bge-m3:latest`, dilengkapi `verify_embedding_ready()` sebelum loop dimulai.
4. **Pemisahan Ekstraksi Klaim Atomik & Kalibrasi Prompt Ketat:**
   Menambahkan `GT_STATEMENT_GENERATOR_PROMPT` dan memperketat seluruh prompt NLI & *Answer Correctness* agar mewajibkan bukti eksplisit (nomor Pasal/Ayat, subjek hukum, nominal sanksi).
5. **Dukungan Judge Ke-4 (`gemma3:12b`) & Flag `think` Kondisional:**
   Menambahkan preset `gemma3:12b` (`think=None`) dan hanya mengirim parameter `"think"` ke Ollama jika tidak `None` (`gemma4:26b` & `gemma4:31b` tetap `think=False`).
6. **Kalibrasi Memori & Isolasi Output:**
   Menurunkan default `num_ctx` menjadi `16384` (fallback `12288`), menambahkan `--run-suffix adjusted`, mengarahkan output default ke `output/adjustment_output` (lokal) / `hasil/hasil_adjust` (HPC), serta membuat skrip SLURM baru `run_ragas_adjust.sbatch`.

---

## [v1.0.0] — Versi Default / Initial Release (Commit `4645643`, November 2026)

### Fitur Awal yang Dibangun
- Implementasi pipeline evaluasi 3 metrik RAGAS (*Faithfulness*, *Context Recall*, *Answer Correctness*) beserta ekstraksi *reasoning* rinci per baris pada dataset `Scenario-Perikanan-QA` (Federated & Naive RAG, 100 baris).
- Mendukung 3 model LLM Judge: `gpt-4o` (OpenAI), `gemma4:26b` (`think=False`), dan `gemma4:31b` (`think=False`).
- Fitur *auto-resume checkpoint* per baris agar aman terhadap batas waktu (*time limit*) partisi SLURM.
- Menghasilkan 5 file CSV per model (3 file *reasoning* per metrik, 1 file gabungan, 1 file ringkasan `_summary.csv`).
- Skrip SLURM awal (`run_ragas_hpc.sbatch`, `sbatch_gpt4o.sbatch`, `sbatch_gemma4_26b.sbatch`, `sbatch_gemma4_31b.sbatch`) dan panduan `PANDUAN_HPC_RAGAS.md`.

### Ringkasan Skor Baseline Awal (Dataset Federated, 100 Baris)
| Model Judge | Faithfulness | Context Recall | Answer Correctness | Catatan |
| :--- | :---: | :---: | :---: | :--- |
| `gemma3:12b` *(input acuan)* | 0.8148 | 0.9410 | 0.6241 | Skor bawaan dataset input |
| `gpt-4o` *(default)* | 0.5423 | 0.1287 | 0.5113 | Terdampak *hard truncation* 80K & embedding OpenAI |
| `gemma4:26b` *(default)* | 0.3443 | 0.3704 | 0.5495 | Terdampak *hard truncation* 80K & prompt longgar |
| `gemma4:31b` *(default)* | 0.2264 | 0.1376 | 0.5115 | Terdampak *hard truncation* 80K & `num_ctx=32768` |

> **Kesimpulan dari v1.0.0:** Perbedaan skor yang ekstrem (terutama *Context Recall* yang jatuh ke `0.1287–0.1376` pada `gpt-4o` & `gemma4:31b`) mendorong evaluasi diagnostik dan lahirnya perbaikan bertahap di **v2.0.0 (Adjust V1)** hingga **v2.1.0 (Adjust V2.1)**.
