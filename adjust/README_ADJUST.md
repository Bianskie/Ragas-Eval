# README — Evaluasi RAGAS Adjusted (Map-Reduce Evidence Verification & Unified BGE-M3)

Dokumen ini merupakan dokumentasi khusus untuk pembaruan (**Adjustment**) pada evaluator RAGAS (`run_ragas_eval.py`) beserta skrip SLURM baru (`run_ragas_adjust.sbatch`), mencakup:
1. Apa saja yang diubah pada kode dan mengapa perubahan tersebut dilakukan.
2. Kejelasan lokasi folder output (lokal vs server HPC BRIN).
3. Panduan implementasi lengkap langkah demi langkah di server HPC (100% via `sbatch`).

---

## 1. Latar Belakang Dilakukannya Adjustment

Pada eksperimen RAGAS versi awal terhadap dataset **Federated RAG (`perikanan_federated_eval_gemma3judge.csv`)**, ditemukan beberapa sumber bias dan penurunan akurasi penilaian:
1. **Pemotongan Tengah Konteks (*Hard Truncation*):** Panjang konteks Federated mencapai **~152.000 karakter** per baris. Versi lama memotong konteks di batas 80.000 karakter (mengambil 70% awal + 30% akhir) sehingga pasal-pasal penting yang berada di tengah dokumen terbuang sebelum sempat dibaca oleh LLM Judge.
2. **Alat Ukur Embedding Tidak Seragam:** Pada metrik *Answer Correctness*, `gpt-4o` sebelumnya memakai embedding OpenAI (`text-embedding-3-small`), sedangkan model Ollama (`gemma4:26b`, `gemma4:31b`) memakai `bge-m3:latest`. Perbedaan ruang vektor ini membuat skor *semantic similarity* antar-judge tidak sepenuhnya setara (*apple-to-apple*).
3. **Risiko Halusinasi Evaluator & Asumsi Implisit:** Prompt lama belum melarang secara tegas pemberian nilai `1` berdasarkan asumsi implisit/pengetahuan luar, belum memisahkan ekstraksi klaim atomik pada *Context Recall*, dan belum memvalidasi apakah `chunk_id` yang dikutip evaluator benar-benar eksis di dalam konteks.
4. **Efek *Lost in the Middle* & Beban VRAM:** Mengirimkan puluhan ribu karakter dalam satu prompt besar pada `num_ctx=32768` membuat fokus atensi LLM Judge menurun dan rawan terkena *noise* lintas undang-undang (misalnya pasal KUHP yang tidak relevan).

---

## 2. Daftar Lengkap Perubahan Kode (`run_ragas_eval.py`) dan Tujuannya

| No | Bagian yang Diubah | Sebelumnya (Versi Awal) | Sesudah Adjustment (Versi Baru) | Tujuan Perubahan |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Pembacaan Konteks Panjang** (`split_context_into_batches`, `extract_evidence_map_reduce`, `EVIDENCE_EXTRACTOR_PROMPT`) | `prepare_context_for_prompt()` memotong bagian tengah konteks saat melebihi 80.000 karakter. | **Arsitektur *Evidence Map -> Final Reduce***: Memisahkan `-----Entities-----` & `-----Sources-----`, memecah `Sources` tepat di batas regex `chunk-<hash>,doc-<hash>` menjadi potongan $\le 25.000$ karakter (`--batch-chars 25000`) dengan tumpang tindih 1 chunk (`--overlap-chunks 1`). Tahap **MAP** menyisir **100% potongan sampai ujung** untuk mengekstrak bukti relevan saja; tahap **REDUCE** menggabungkan seluruh bukti bersih untuk verifikasi akhir sekaligus. | Membaca 100% konteks tanpa membuang pasal di tengah, menjaga keutuhan teks pasal, menyaring *noise* lintas UU, dan tetap mendukung penalaran **multi-hop lintas pasal**. |
| **2** | **Validasi Anti-Halusinasi `chunk_id`** | Tidak ada pemeriksaan apakah `chunk_id` yang disebut LLM benar-benar ada di konteks. | Setiap `chunk_id` berawalan `chunk-` hasil ekstraksi diverifikasi keberadaannya di `raw_context`; jika tidak eksis otomatis diganti menjadi penanda `BATCH_<idx>`, plus deduplikasi bukti. | Mencegah LLM Judge mengarang nomor `chunk_id` (*hallucinated citation*) dan menjaga bukti tetap akurat. |
| **3** | **Standardisasi Embedding + Preflight Check** (`compute_embedding_similarity`, `verify_embedding_ready`) | `gpt-4o` memakai `text-embedding-3-small` (OpenAI), sedangkan Ollama memakai `bge-m3:latest`. | Semua 4 model judge (**termasuk `gpt-4o`**) diseragamkan memakai `--embed-provider ollama --embed-model bge-m3:latest`. Ditambahkan `verify_embedding_ready()` di awal eksekusi. | Menjamin perbandingan skor *Answer Correctness* (25% komponen *semantic similarity*) **100% adil & setara** antar-judge, serta gagal cepat jika server embedding belum siap. |
| **4** | **Pemisahan Ekstraksi Klaim Atomik & Kalibrasi Prompt Ketat** (`GT_STATEMENT_GENERATOR_PROMPT`, `FAITHFULNESS_NLI_PROMPT`, `CONTEXT_RECALL_NLI_PROMPT`, `ANSWER_CORRECTNESS_PROMPT`) | *Context Recall* memecah *Ground Truth* sekaligus menilai atribusi dalam 1 panggilan prompt; instruksi penilaian masih longgar. | Menambahkan `GT_STATEMENT_GENERATOR_PROMPT` khusus untuk memecah *Ground Truth* (termasuk gabungan "Pasal A jo Pasal B") menjadi klaim atomik terpisah. Semua prompt NLI & *Answer Correctness* diperketat: wajib bukti eksplisit (nomor Pasal/Ayat, subjek hukum, nominal sanksi), dilarang asumsi implisit, dan pasal/sanksi keliru wajib masuk **FP** (bukan TP). | Menghilangkan skor bias akibat asumsi implisit, meningkatkan ketepatan verifikasi tiap pasal, dan menghasilkan *reasoning* yang objektif. |
| **5** | **Dukungan Model Judge Ke-4 (`gemma3:12b`) & Flag `think` Kondisional** | Hanya 3 model (`gpt-4o`, `gemma4:26b`, `gemma4:31b`) dan selalu mengirim `"think": false`. | Menambahkan preset `gemma3:12b` (`think: None`). Flag `"think"` hanya dikirim ke Ollama `/api/chat` jika nilainya tidak `None` (`gemma4:26b` & `gemma4:31b` tetap `"think": False`). | Memungkinkan evaluasi ulang baseline `gemma3:12b` dengan pipeline *adjusted* yang sama tanpa memicu error parameter `think`. |
| **6** | **Kalibrasi Context Window (`num_ctx=16384`)** | Default `num_ctx=32768`. | Default diturunkan menjadi `--num-ctx 16384` (dengan fallback retry `12288`). | Lebih hemat VRAM di GPU A100 dan lebih stabil karena tiap potongan batch $\le 25.000$ karakter dan hasil reduksi $\le 32.000$ karakter sudah muat lega di `16384` token. |
| **7** | **Isolasi Folder & Suffix Output (`--run-suffix adjusted` & Default Output Dir)** | Default `--output-dir output` tanpa akhiran khusus. | Default `--output-dir` di `run_ragas_eval.py` diarahkan ke `output/adjustment_output` (lokal), dan di `run_ragas_adjust.sbatch` diarahkan ke `hasil/hasil_adjust` (HPC). Setiap subfolder & file otomatis diberi akhiran `_adjusted`. | Mencegah hasil eksperimen baru menimpa hasil evaluasi lama (`federated_gpt4o`, `federated_gemma4_26b`, `federated_gemma4_31b`). |

---

## 3. Penjelasan Lokasi Folder Output (Lokal vs Server HPC)

Berdasarkan penelusuran dokumentasi sebelumnya (`pengujian_lightrag/README.md`, `pengujian_lightrag/uji_ragas/run_ragas_hpc.sbatch`, dan `PANDUAN_HPC_RAGAS.md`), berikut peta direktori yang tepat agar tidak bingung:

### A. Di Server HPC BRIN (`pharjawirya@mahoni01`)
Folder kerja proyek evaluasi RAGAS Anda di HPC adalah **`~/task/ragas_task/`**.
- Pada skrip eksperimen lama (`pengujian_lightrag/uji_ragas/run_ragas_hpc.sbatch`), output disimpan di folder **`~/task/ragas_task/hasil/`**.
- Pada skrip eksperimen `ragas_eval` tahap pertama, output disimpan di folder **`~/task/ragas_task/output/`**.
- **Untuk versi Adjusted (`run_ragas_adjust.sbatch`)**, output secara default diarahkan ke:
  ```text
  ~/task/ragas_task/hasil/hasil_adjust/
  ```
  Folder `hasil/hasil_adjust` **tidak perlu dibuat manual dengan susah payah** karena di dalam `run_ragas_adjust.sbatch` sudah ada perintah otomatis:
  ```bash
  cd "${SLURM_SUBMIT_DIR:-$HOME/task/ragas_task}"
  mkdir -p "$OUTPUT_DIR_ARG"   # default: hasil/hasil_adjust
  ```
  Sehingga saat `sbatch run_ragas_adjust.sbatch ...` dijalankan dari `~/task/ragas_task/`, SLURM akan otomatis membuat struktur berikut di HPC:
  ```text
  ~/task/ragas_task/
  ├── input/
  │   ├── perikanan_federated_eval_gemma3judge.csv
  │   └── perikanan_naive_eval_gemma3judge.csv
  ├── run_ragas_eval.py               (versi adjusted)
  ├── run_ragas_adjust.sbatch         (skrip SLURM baru)
  ├── output/                         (hasil evaluasi versi lama — tetap aman!)
  └── hasil/
      └── hasil_adjust/               (hasil evaluasi versi ADJUSTED — dibuat otomatis!)
          ├── federated_gpt4o_adjusted/
          ├── federated_gemma3_12b_adjusted/
          ├── federated_gemma4_26b_adjusted/
          └── federated_gemma4_31b_adjusted/
  ```

### B. Di Laptop Lokal (`d:\magang brin\ragas_eval\`)
- Default `--output-dir` di dalam `run_ragas_eval.py` sudah diarahkan ke **`output/adjustment_output`** (`d:\magang brin\ragas_eval\output\adjustment_output\`).
- Jadi jika suatu saat Anda menjalankan `run_ragas_eval.py` langsung di lokal, ataupun saat Anda mengunduh hasil dari `~/task/ragas_task/hasil/hasil_adjust/` di HPC ke laptop, semuanya tersimpan rapi di **`d:\magang brin\ragas_eval\output\adjustment_output\`** terpisah dari hasil lama (`output/federated_*`).

---

## 4. Panduan Implementasi Lengkap di Server HPC (100% via `sbatch`)

### TAHAP 1: Kirim File Update (`run_ragas_eval.py` & `run_ragas_adjust.sbatch`) ke `~/task/ragas_task` di HPC

Karena file `input/*.csv` sudah ada di `~/task/ragas_task/input/` di HPC, Anda **hanya perlu meng-upload 2 file script yang baru**: `run_ragas_eval.py` dan `run_ragas_adjust.sbatch` (plus `README_ADJUST.md` bila perlu).

Pilih salah satu jalur transfer yang paling mudah di tempat Anda:

#### Opsi A: Pakai Paket Base64 Ultra-Ringan (`ragas_adjust_update.b64` — hanya ~26 KB!)
Di folder lokal `d:\magang brin\ragas_eval\` sudah disiapkan file **`ragas_adjust_update.b64`** (~26 KB, berisi `run_ragas_eval.py`, `run_ragas_adjust.sbatch`, dan `README_ADJUST.md` berformat Linux LF).
1. **Lewat GitHub Gist:** Copy-paste isi `ragas_adjust_update.b64` ke Gist -> klik **Raw** -> copy URL Raw-nya, lalu jalankan di terminal HPC:
   ```bash
   cd ~/task/ragas_task
   curl -sL "<URL_RAW_GIST_UPDATE>" | base64 -d | tar -xJvf -
   chmod +x run_ragas_eval.py run_ragas_adjust.sbatch
   ```
2. **Atau Tanpa Gist (Langsung Paste ke Terminal HPC karena cuma ~26 KB):**
   ```bash
   cd ~/task/ragas_task
   cat << 'EOF' | base64 -d | tar -xJvf -
   ```
   Paste isi `ragas_adjust_update.b64`, tekan **Enter**, ketik `EOF`, lalu tekan **Enter** dan jalankan `chmod +x run_ragas_eval.py run_ragas_adjust.sbatch`.

#### Opsi B: Pakai `scp` Langsung dari PowerShell Laptop
```powershell
cd "d:\magang brin\ragas_eval"
scp run_ragas_eval.py run_ragas_adjust.sbatch README_ADJUST.md pharjawirya@<alamat-hpc>:~/task/ragas_task/
```

#### Opsi C: Pakai Drag & Drop di VS Code Remote-SSH / MobaXterm
Tarik file `run_ragas_eval.py` dan `run_ragas_adjust.sbatch` langsung ke `/home/pharjawirya/task/ragas_task/`.

---

### TAHAP 2: Masuk Environment & Verifikasi File di HPC

Login ke HPC dan pastikan berada di `~/task/ragas_task`:
```bash
cd ~/task/ragas_task

# 1. Aktifkan Conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate lightrag_env

# 2. Pastikan format baris Linux (LF) & izin eksekusi
sed -i 's/\r$//' run_ragas_eval.py run_ragas_adjust.sbatch
chmod +x run_ragas_eval.py run_ragas_adjust.sbatch

# 3. Pastikan folder hasil/hasil_adjust siap & cek kelengkapan file
mkdir -p hasil/hasil_adjust
ls -lh run_ragas_eval.py run_ragas_adjust.sbatch input/
```

---

### TAHAP 3: Uji Coba Cepat (*Smoke Test* 2 Baris) via `sbatch`

> **PENTING:** Selalu jalankan pengujian melalui `sbatch` agar berjalan di *compute node* A100, bukan di *login node*.

Jalankan uji coba 2 baris pada dataset `federated` menggunakan `gemma4:26b` ke folder sementara `hasil/hasil_adjust_test`:

```bash
cd ~/task/ragas_task
sbatch run_ragas_adjust.sbatch gemma4:26b federated 2 hasil/hasil_adjust_test
```

Pantau status dan log-nya:
```bash
squeue -u $USER
tail -f ragas_adjust_<JOB_ID>.log
```

**Tanda uji coba 100% berhasil di log:**
1. Muncul `[OK] Preflight embedding 'bge-m3:latest' (ollama) berhasil (test sim=...)`.
2. Muncul `Map-Reduce     : batch_chars=25000, overlap_chunks=1`.
3. Di akhir log muncul `[SELESAI] Hasil Evaluasi RAGAS Adjusted tersimpan di: .../hasil/hasil_adjust_test/`.
4. Saat dicek `ls -lh hasil/hasil_adjust_test/federated_gemma4_26b_adjusted/` terdapat 5 file CSV berakhiran `_adjusted.csv`.

Jika sudah sukses, hapus folder uji coba tersebut:
```bash
rm -rf hasil/hasil_adjust_test
```

---

### TAHAP 4: Menjalankan Evaluasi 100 Baris Penuh Per Model via `sbatch`

> **CATATAN KHUSUS GPT-4o:**
> Pada versi *adjusted*, model **`gpt-4o` tetap membutuhkan Ollama (`bge-m3:latest`)** untuk menghitung *semantic similarity* secara seragam. Skrip `run_ragas_adjust.sbatch` **sudah otomatis** membuka SSH tunnel ke `mahoni01:11435` (dan fallback ke Ollama lokal jika `mahoni01` mati) serta mengecek `bge-m3:latest` bahkan saat menjalankan `gpt-4o`.

#### 1. Model OpenAI GPT-4o (`gpt-4o`)
Set `OPENAI_API_KEY` terlebih dahulu, lalu submit dengan `--export=ALL`:
```bash
cd ~/task/ragas_task
export OPENAI_API_KEY="sk-proj-xxxxxxxxxxxxxxxxxxxxxxxx"

# Dataset federated (default):
sbatch --export=ALL run_ragas_adjust.sbatch gpt-4o federated

# (Opsional jika ingin sekaligus mengevaluasi naive & federated):
# sbatch --export=ALL run_ragas_adjust.sbatch gpt-4o all
```

#### 2. Model Ollama (`gemma3:12b`, `gemma4:26b`, `gemma4:31b`) — Berurutan Otomatis Anti-Rebutan VRAM
Agar ketiga model Ollama berjalan terpisah per *job* namun tidak saling berebut memori VRAM di server Ollama bersama (`mahoni01:11435`), gunakan `--dependency=afterok`:

```bash
cd ~/task/ragas_task

# 1. Submit Gemma3:12B terlebih dahulu
J1=$(sbatch --parsable run_ragas_adjust.sbatch gemma3:12b federated)
echo "Job Gemma3:12B  : $J1"

# 2. Submit Gemma4:26B (otomatis jalan tepat setelah J1 selesai)
J2=$(sbatch --parsable --dependency=afterok:$J1 run_ragas_adjust.sbatch gemma4:26b federated)
echo "Job Gemma4:26B  : $J2"

# 3. Submit Gemma4:31B (otomatis jalan tepat setelah J2 selesai)
J3=$(sbatch --parsable --dependency=afterok:$J2 run_ragas_adjust.sbatch gemma4:31b federated)
echo "Job Gemma4:31B  : $J3"
```

*(Jika Anda hanya ingin menjalankan 1 model tertentu saja secara manual, misalnya hanya `gemma4:26b`, cukup jalankan `sbatch run_ragas_adjust.sbatch gemma4:26b federated`.)*

---

### TAHAP 5: Memantau Progres, Auto-Resume, & Mengunduh Hasil ke Laptop

#### 1. Pantau Antrean & Log Real-Time
```bash
squeue -u $USER
tail -f ragas_adjust_<JOB_ID>.log
```

#### 2. Jika Terkena Batas Waktu (*Time Limit* Partisi `a100-short`)
Karena proses **Map-Reduce** membaca 100% potongan konteks (~6–7 potongan per baris untuk Faithfulness & Context Recall), waktu eksekusi per 100 baris lebih lama dibanding versi lama.
- Jangan khawatir jika job berhenti sebelum baris ke-100: `run_ragas_eval.py` menyimpan *checkpoint* setiap 1 baris selesai ke dalam `hasil/hasil_adjust/<system>_<judge>_adjusted/`.
- Cukup jalankan ulang perintah `sbatch` yang sama — skrip otomatis melanjutkan dari baris terakhir (`[RESUME] Melanjutkan dari baris ke-X/100`).

#### 3. Cek Ringkasan Skor Akhir di HPC
```bash
head -n 10 hasil/hasil_adjust/*/*_summary.csv
```
Pastikan seluruh model sudah mencapai `N_Rows=100` dan `N_Scored=100`.

#### 4. Unduh Hasil dari HPC (`hasil/hasil_adjust/`) ke Folder Lokal (`output/adjustment_output/`)
- **Lewat `scp` dari PowerShell laptop:**
  ```powershell
  scp -r pharjawirya@<alamat-hpc>:~/task/ragas_task/hasil/hasil_adjust/* "d:\magang brin\ragas_eval\output\adjustment_output\"
  ```
- **Lewat VS Code Remote-SSH / MobaXterm:**
  Kompres dulu di terminal HPC:
  ```bash
  cd ~/task/ragas_task/hasil
  tar -czvf hasil_adjust.tar.gz hasil_adjust/
  ```
  Klik kanan `hasil_adjust.tar.gz` -> **Download...**, lalu ekstrak isinya ke `d:\magang brin\ragas_eval\output\adjustment_output\`.
