# Evaluasi RAGAS — Scenario-Perikanan-QA (Default, Adjust V1, & Adjust V2.1)

Repositori/workspace ini berisi rangkaian kode evaluasi metrik **RAGAS** (*Faithfulness*, *Context Recall*, dan *Answer Correctness* beserta *reasoning* lengkapnya) untuk dataset **Scenario-Perikanan-QA** (data eksperimen M Arjun Dewana) menggunakan 4 model LLM Judge: **OpenAI GPT-4o**, **Gemma3:12B**, **Gemma4:26B (`think=False`)**, dan **Gemma4:31B (`think=False`)**.

---

## 1. Struktur Folder Workspace

```text
ragas_eval/
├── README.md                         # Dokumentasi utama ini (penjelasan lengkap semua versi)
├── CHANGELOG.md                      # Log versi lengkap (v1.0.0 -> v2.0.0 -> v2.1.0 -> v2.1.1)
├── run_ragas_eval.py                 # Script utama di root (tidak diubah)
├── run_ragas_hpc.sbatch              # Script SLURM versi awal (Default)
├── sbatch_gpt4o.sbatch               # Script SLURM per-model (Default)
├── sbatch_gemma4_26b.sbatch          # Script SLURM per-model (Default)
├── sbatch_gemma4_31b.sbatch          # Script SLURM per-model (Default)
├── PANDUAN_HPC_RAGAS.md              # Panduan HPC versi awal
│
├── adjust/                           # === VERSI ADJUST 1 (V1: Map-Reduce + Unified BGE-M3) ===
│   ├── run_ragas_eval_adjust.py      # Script evaluator Adjust V1 (sesuai rencana slide PPT)
│   ├── run_ragas_adjust.sbatch       # Script SLURM untuk Adjust V1
│   ├── README_ADJUST.md              # Dokumentasi teknis & panduan HPC Adjust V1
│   └── ragas_adjust_update.b64       # Paket transfer base64 untuk HPC
│
├── adjust2/                          # === VERSI ADJUST 2 (V2.1: Hybrid Verbatim + BG+Q + JSON Stabil) ===
│   ├── run_ragas_eval_adjust_v2.py   # Script evaluator Adjust V2.1 (final & terkalibrasi)
│   ├── run_ragas_adjust_v2.sbatch    # Script SLURM untuk Adjust V2.1
│   └── buat_rekap.py                 # Script rekap otomatis (Markdown + Excel/CSV + Audit CR)
│
├── input/                            # Dataset input eksperimen M Arjun Dewana
│   ├── perikanan_federated_eval_gemma3judge.csv
│   └── perikanan_naive_eval_gemma3judge.csv
├── contoh_output/                    # Contoh format keluaran reasoning RAGAS dari pembimbing
└── output/                           # Hasil evaluasi lokal (Default, Adjust V1, Adjust V2.1)
```

---

## 2. Cek Pemenuhan Tugas Khusus Pabian (PDF Bagian 2 & Bagian 3)

Berdasarkan dokumen **Framework RAG Chatbot Hukum (Tugas Pabian)**, berikut pemetaan pemenuhan **Bagian 2** dan **Bagian 3**:

| Tugas di PDF | Syarat / Permintaan Pembimbing | Status di Program (`adjust2` / V2.1) |
| :--- | :--- | :--- |
| **Bagian 2.1** | Evaluasi RAGAS menggunakan **OpenAI GPT-4o**, **Gemma4:26B (`think:false`)**, dan **Gemma4:31B (`think:false`)**. | **Terpenuhi** (mendukung ketiganya + baseline `gemma3:12b`). |
| **Bagian 2.2** | Menggunakan data hasil eksperimen M Arjun Dewana (`Scenario-Perikanan-QA`) tanpa menjalankan ulang RAG dari awal. | **Terpenuhi** (membaca langsung CSV di `input/`). |
| **Bagian 2.3** | Mengeluarkan **output reasoning RAGAS** untuk tiap metrik mengikuti format contoh. | **Terpenuhi** (menghasilkan 5 CSV: detail reasoning Faithfulness, Context Recall, Answer Correctness, tabel gabungan, dan summary). |
| **Bagian 2.4** | Hanya memakai 4 input: `(1) Background_Scenario + Question` (digabung jadi satu teks Question), `(2) Ground_Truth`, `(3) Answer`, `(4) Context`. | **Terpenuhi penuh di Adjust V2.1** (`combined_question` menggabungkan `Background_Scenario` + `Question` ke seluruh prompt). |
| **Bagian 2.5** | Dijalankan di **DGX A100** (HPC BRIN). | **Terpenuhi** (tersedia skrip SLURM `run_ragas_adjust_v2.sbatch` untuk partisi `a100-short`). |
| **Bagian 3** | **RAGAS dengan *context-budgeting*** (Catatan `[IN12R11]`: perbaikan solusi perhitungan skor saat membaca konteks panjang dengan budget token terbatas). | **Terpenuhi penuh di Adjust V2.1** lewat *Hybrid Verbatim Chunk Retrieval* deterministik dengan budget ketat **24.000 karakter** (`num_ctx=16384`). |

---

## 3. Penjelasan Sederhana: Masalah di Setiap Versi & Solusinya

Bagian ini menjelaskan secara sederhana perjalanan perbaikan dari **Versi Default** → **Adjust V1** → **Adjust 2 (V2.1)**.

### A. Versi Default (Tahap Awal)

**Masalah yang ditemukan:**
1. **Konteks terlalu panjang lalu dipotong paksa di tengah (*Hard Truncation*):**
   Data konteks dari sistem RAG mencapai **~152.000 karakter** per pertanyaan. Versi default hanya mengambil 80.000 karakter (awal + akhir) dan membuang bagian tengahnya. Akibatnya, pasal-pasal hukum penting yang kebetulan ada di tengah hilang sebelum sempat dibaca oleh AI penilai (*Judge*).
2. **Alat ukur kemiripan makna (*Embedding*) tidak seragam:**
   Saat menghitung *Answer Correctness*, `GPT-4o` memakai embedding milik OpenAI (`text-embedding-3-small`), sedangkan model lokal (`Gemma`) memakai `bge-m3:latest`. Ibarat menimbang barang pakai dua timbangan berbeda, hasilnya jadi tidak adil untuk dibandingkan.
3. **Aturan penilaian (*Prompt*) masih longgar:**
   AI penilai belum dilarang tegas memakai pengetahuan luar atau menebak-nebak, dan belum ada pemeriksaan apakah kode sumber (`chunk_id`) yang dikutip benar-benar ada di teks.
4. **Beban memori besar & AI susah fokus (*Lost in the Middle*):**
   Memasukkan teks sangat panjang sekaligus (`num_ctx=32768`) membuat VRAM cepat penuh dan AI sering melewatkan informasi penting di tengah bacaan.

---

### B. Versi Adjust 1 / V1 (Folder `adjust/`)

Versi ini menerapkan rencana perbaikan awal (sesuai slide PPT):
- **Solusi yang diterapkan di V1:**
  1. **Map-Reduce (Baca Bertahap):** Konteks ~152.000 karakter tidak lagi dipotong tengah, melainkan dipecah rapi di batas `chunk_id` menjadi potongan kecil (≤ 25.000 karakter dengan tumpang tindih 1 chunk). AI membaca semua potongan satu per satu untuk mengambil bukti penting (*Map*), lalu menggabungkannya untuk penilaian akhir (*Reduce*).
  2. **Embedding Diseragamkan:** Semua model judge (termasuk `GPT-4o`) wajib memakai embedding yang sama: `bge-m3:latest`.
  3. **Prompt Diperketat + Validasi `chunk_id`:** Memecah *Ground Truth* menjadi klaim-klaim tunggal dan melarang AI mengarang `chunk_id`.
  4. **Hemat Memori:** `num_ctx` diturunkan ke `16384`.

**Masalah baru yang ditemukan saat V1 dijalankan:**
1. **Ringkasan oleh LLM (*Map-Reduce*) lambat dan tidak konsisten:**
   Karena setiap potongan konteks harus "diringkas" dulu oleh LLM, jumlah panggilan ke AI jadi sangat banyak (lama/rawan *timeout* di HPC). Selain itu, tiap model judge menghasilkan ringkasan bukti yang beda-beda, dan kadang detail penting pasal ikut hilang saat diringkas.
2. **Fakta skenario belum digabung ke pertanyaan:**
   Kolom `Background_Scenario` belum digabung dengan `Question`. Akibatnya, saat jawaban menyebut fakta kasus dari skenario (misal lokasi kejadian atau tindakan pelaku), AI penilai mengira jawaban itu mengarang (halusinasi) dan menurunkan skor *Faithfulness*.
3. **Terlalu kaku terhadap cacat OCR & info lintas potongan:**
   Dokumen PDF undang-undang hasil scan (OCR) kadang kehilangan label ayat seperti `(1)` atau `(2)`, dan judul UU (misal *UU No. 45 Tahun 2009*) sering hanya tertulis di potongan lain. Judge yang terlalu kaku langsung memberi skor `0` padahal isi pasalnya cocok.
4. **Output JSON kadang terpotong (*Truncated JSON*):**
   Batas panjang jawaban AI (`num_predict=2048`) kadang kurang panjang untuk pertanyaan dengan banyak klaim, sehingga JSON terpotong di tengah dan gagal dibaca program.

---

### C. Versi Adjust 2 / V2.1 (Folder `adjust2/`) — Versi Final

Versi ini memperbaiki tuntas seluruh kelemahan di V1 sekaligus memenuhi syarat *context-budgeting* secara objektif:

1. **Context-Budgeting dengan *Hybrid Verbatim Chunk Retrieval* (Pengganti Map-Reduce LLM):**
   - Alih-alih menyuruh LLM meringkas konteks, program sekarang memilih potongan teks **asli apa adanya (*verbatim*)** secara otomatis dan deterministik hingga pas di batas **24.000 karakter** (`num_ctx=16384`).
   - Urutan prioritas pemilihan potongan:
     - **Prioritas 1:** Potongan yang secara persis menyebut **nomor Pasal** yang ditanyakan/diklaim.
     - **Prioritas 2:** Potongan yang menyebut **nomor & tahun UU** terkait.
     - **Prioritas 3:** Potongan paling mirip secara makna menggunakan embedding **`bge-m3:latest`**, ditambah daftar **Entitas relevan**.
   - **Hasilnya:** Jauh lebih cepat, **100% seragam** (semua judge menerima potongan bukti asli yang persis sama), dan tidak ada teks pasal yang berubah karena ringkasan.
2. **Penggabungan `Background_Scenario` + `Question`:**
   - Latar belakang kasus dan pertanyaan digabung menjadi satu (`combined_question`) di seluruh tahap (pemecahan klaim, pencarian bukti, dan penilaian 3 metrik). Premis kasus tidak lagi dianggap halusinasi, sekaligus memenuhi instruksi wajib PDF Bagian 2.
3. **Kalibrasi Prompt Sadar OCR, Lintas-Chunk, & Premis Skenario:**
   - Judge tetap ketat menilai kecocokan nomor Pasal, subjek hukum, dan nominal sanksi, tetapi tidak lagi menghukum secara tidak adil jika label ayat terpotong OCR, judul UU ada di chunk lain, atau kalimat hanya mengulang fakta skenario.
4. **Stabilisasi JSON Dinamis:**
   - `num_predict` dinaikkan menjadi `4096`. Jika masih gagal parsing JSON saat retry, batas token otomatis ditambah (`+2048` hingga maksimal `8192`) dan *temperature* dinaikkan perlahan agar AI keluar dari kebuntuan.
5. **Rekap & Audit Diagnostik Otomatis (`buat_rekap.py`):**
   - Membuat laporan lengkap (`.md` dan `.xlsx`/`.csv`) berisi perbandingan skor antar-model, keselarasan model lokal terhadap `GPT-4o` (MAE & korelasi Pearson `r`), perbandingan V1 vs V2.1, audit log SLURM, serta pembuktian objektif mengapa skor *Context Recall* berada di kisaran `~0.28–0.32` (yaitu karena keterbatasan *chunking* & *retrieval* pada data RAG asal — bukan bug pada evaluator).

---

## 4. Cara Menjalankan di Workspace Lokal maupun HPC

### A. Menjalankan Adjust V2.1 di Workspace Lokal (Windows PowerShell)
Jalankan dari folder root `d:\magang brin\ragas_eval`:
```powershell
# Uji coba 2 baris dengan Gemma4:26B (pastikan Ollama lokal/tunnel aktif)
python adjust2/run_ragas_eval_adjust_v2.py --judge gemma4:26b --dataset federated --max-rows 2

# Jalankan GPT-4o (100 baris penuh)
$env:OPENAI_API_KEY="sk-proj-..."
python adjust2/run_ragas_eval_adjust_v2.py --judge gpt-4o --dataset federated
```
Output lokal tersimpan otomatis di `output/adjustment_output_v2/`.

### B. Menjalankan Adjust V2.1 di HPC BRIN (via SLURM `sbatch`)
```bash
# Dari folder root proyek (misal ~/task/ragas_task)
sbatch adjust2/run_ragas_adjust_v2.sbatch gemma4:26b federated
sbatch adjust2/run_ragas_adjust_v2.sbatch gemma4:31b federated

# Untuk GPT-4o
export OPENAI_API_KEY="sk-proj-..."
sbatch --export=ALL adjust2/run_ragas_adjust_v2.sbatch gpt-4o federated
```
Output HPC tersimpan otomatis di `hasil/hasil_adjust_v2/`.

### C. Membuat Laporan Rekap Otomatis (V2.1)
```bash
python adjust2/buat_rekap.py
```
Hasil rekap tersimpan di folder `rekap_dokumentasi/` dalam format `REKAP_EVALUASI_RAGAS_V2_1.md` dan `REKAP_EVALUASI_RAGAS_V2_1.xlsx` (atau folder `tabel_csv/` jika `openpyxl` belum terpasang).
