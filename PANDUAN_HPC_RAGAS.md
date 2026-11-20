# Panduan Lengkap & Menyeluruh Evaluasi RAGAS di Server HPC BRIN (Dari Awal Sampai Akhir)

---

## 0. Penjelasan Penting: Pilih `ragas_eval_full.b64` atau `ragas_eval_ringan.b64`?

**Keduanya (`ragas_eval_full.b64` maupun `ragas_eval_ringan.b64`) SAMA-SAMA SUDAH BERISI KEDUA FILE CSV INPUT (`input/perikanan_naive_eval_gemma3judge.csv` & `input/perikanan_federated_eval_gemma3judge.csv` lengkap 100 baris)!**

Berikut perbedaan ketiganya agar tidak bingung:

| Nama File `.b64` | Ukuran | Apakah Berisi File CSV `input/`? | Penjelasan Isi | Rekomendasi |
| :--- | :--- | :--- | :--- | :--- |
| **`ragas_eval_full.b64`** | **543 KB** | **YA, LENGKAP 100% UTUH** | Berisi semua script `.py`, semua `.sbatch`, **DAN** seluruh file CSV `input/` asli (utuh 16 kolom: 5 kolom data sistem + 11 kolom skor `gemma3judge` lama). Sudah dikompres dengan `tar.xz` & dipotong 76 karakter/baris sehingga **tidak akan Error 500** di Gist. | **PILIHAN UTAMA (Gunakan ini dulu!)** |
| **`ragas_eval_ringan.b64`** | **289 KB** | **YA, LENGKAP 100 BARIS** | Berisi semua script `.py`, semua `.sbatch`, **DAN** kedua file CSV `input/` (100 baris penuh untuk `Question`, `Background_Scenario`, `Ground_Truth`, `Answer`, `Context`), hanya membuang 11 kolom skor `gemma3judge` lama yang memang tidak dipakai saat evaluasi ulang. Hasil evaluasi RAGAS-nya **100% identik** dengan `full`. | Gunakan sebagai cadangan jika internet lambat saat upload 543 KB ke Gist. |
| **`ragas_eval_scripts_only.b64`** | **21 KB** | **TIDAK ADA CSV INPUT** | Hanya berisi script `.py` dan `.sbatch` saja tanpa folder `input/`. | Hanya dipakai jika file CSV `input/` sudah ada di HPC. |

> **Kesimpulan:** Gunakan **`ragas_eval_full.b64` (543 KB)** terlebih dahulu karena membawa 100% file `input/` asli secara utuh dan ukurannya sudah sangat ringan untuk GitHub Gist. Jika Gist di browser Anda masih terasa berat, gunakan **`ragas_eval_ringan.b64` (289 KB)** yang juga sudah membawa kedua file CSV `input/` yang akan diuji.

---

## TAHAP 1: Buat GitHub Gist dari Laptop Anda

1. Di VS Code laptop Anda, buka file **`d:\magang brin\ragas_eval\ragas_eval_full.b64`** (543 KB) — atau **`ragas_eval_ringan.b64`** (289 KB).
2. Tekan **`Ctrl + A`** (pilih semua baris) lalu **`Ctrl + C`** (copy).
3. Buka browser dan masuk ke **[https://gist.github.com/](https://gist.github.com/)**.
4. Pada kolom *Filename including extension...*, ketik: `ragas_eval.b64`
5. Pada kotak isi di bawahnya, tekan **`Ctrl + V`** (paste), lalu klik tombol hijau **Create secret gist**.
6. Setelah halaman Gist terbentuk, klik tombol **Raw** (di pojok kanan atas kotak kode Gist).
7. Akan terbuka halaman teks penuh; **copy URL dari address bar browser Anda** (contohnya berakhiran `.../raw/.../ragas_eval.b64`). Simpan URL Raw tersebut untuk Tahap 3.

---

## TAHAP 2: Login ke Server HPC & Siapkan Folder Kerja (Semua Kemungkinan Kondisi Folder)

1. Buka terminal (PowerShell / Command Prompt / MobaXterm) dan login ke HPC:
   ```bash
   ssh pharjawirya@<alamat-hpc>
   ```
2. Setelah masuk di HPC, cek isi folder `~/task/` Anda:
   ```bash
   ls -la ~/task/
   ```

Sekarang ikuti **salah satu dari 2 kemungkinan** di bawah ini sesuai kondisi di HPC Anda:

### Kemungkinan A: Jika Folder `~/task/ragas_eval` BELUM ADA di HPC
Jalankan perintah ini untuk membuat foldernya dari nol dan masuk ke dalamnya:
```bash
mkdir -p ~/task/ragas_eval
cd ~/task/ragas_eval
pwd
# Pastikan outputnya: /home/pharjawirya/task/ragas_eval
```

### Kemungkinan B: Jika Folder `~/task/ragas_eval` (atau `~/task/ragas_task`) SUDAH ADA di HPC
Masuk ke folder tersebut dan cek dulu isinya:
```bash
cd ~/task/ragas_eval
ls -la
```
- **Jika di dalamnya ada file lama yang ingin Anda amankan supaya tidak tertimpa:**
  ```bash
  mkdir -p arsip_lama
  mv *.py *.sbatch *.log *.b64 arsip_lama/ 2>/dev/null || true
  ```
- **Jika isi folder lama tersebut sudah tidak dipakai dan ingin dikosongkan total agar bersih:**
  ```bash
  rm -rf ~/task/ragas_eval/*
  ```

---

## TAHAP 3: Ekstrak Paket Script + File Input CSV ke HPC

Setelah Anda berada di dalam folder `~/task/ragas_eval` di terminal HPC, pilih cara ekstraksi berikut:

### Cara Utama: Ekstrak dari URL Raw GitHub Gist (Yang Dibuat di Tahap 1)
Jalankan perintah di bawah ini (ganti `<URL_RAW_GIST_ANDA>` dengan URL Raw dari Tahap 1, dan perhatikan flag **`-xJvf`** menggunakan huruf **`J` besar**):

```bash
cd ~/task/ragas_eval
curl -sL "<URL_RAW_GIST_ANDA>" | base64 -d | tar -xJvf -
chmod +x *.sbatch run_ragas_eval.py
```

### Cara Cadangan (Jika Gist Tetap Bermasalah / Tanpa Gist Sama Sekali)
Jika suatu saat GitHub sedang gangguan, Anda bisa langsung *copy-paste* isi `ragas_eval_ringan.b64` atau `ragas_eval_full.b64` ke terminal HPC tanpa lewat Gist:
```bash
cd ~/task/ragas_eval
cat << 'EOF' > paket.b64
# (Klik kanan / Paste seluruh isi file .b64 di sini, lalu tekan Enter)
EOF
base64 -d paket.b64 | tar -xJvf -
rm -f paket.b64
chmod +x *.sbatch run_ragas_eval.py
```

---

## TAHAP 4: Verifikasi Apakah Semua Script dan File `input/` Sudah Masuk dengan Benar

Masih di terminal HPC (`~/task/ragas_eval`), jalankan perintah pengecekan ini:

```bash
ls -lh
ls -lh input/
```

**Tanda bahwa ekstraksi 100% berhasil:**
1. Pada `ls -lh`, muncul file:
   - `run_ragas_eval.py`
   - `sbatch_gpt4o.sbatch`
   - `sbatch_gemma4_26b.sbatch`
   - `sbatch_gemma4_31b.sbatch`
   - `run_ragas_hpc.sbatch`
   - `PANDUAN_HPC_RAGAS.md`
2. Pada `ls -lh input/`, muncul kedua file CSV yang akan diuji:
   - `perikanan_naive_eval_gemma3judge.csv`
   - `perikanan_federated_eval_gemma3judge.csv`
3. Cek jumlah baris kedua file CSV input (harus sama-sama 100 baris data):
   ```bash
   python3 -c "import pandas as pd; print('Naive:', len(pd.read_csv('input/perikanan_naive_eval_gemma3judge.csv')), 'baris | Federated:', len(pd.read_csv('input/perikanan_federated_eval_gemma3judge.csv')), 'baris')"
   ```
   Output harus tertulis: `Naive: 100 baris | Federated: 100 baris`.

---

## TAHAP 5: Jalankan Uji Coba 2 Baris (*Smoke Test*) via `sbatch`

> **INGAT ATURAN HPC:** Semua eksekusi wajib menggunakan `sbatch` agar berjalan di *compute node*, bukan di *login node*.

Sebelum menjalankan 100 baris penuh, uji 2 baris pertama terlebih dahulu dengan perintah `sbatch` berikut:

```bash
cd ~/task/ragas_eval
sbatch sbatch_gemma4_26b.sbatch naive 2 output_test
```

Terminal akan mengeluarkan nomor Job ID, misalnya:
`Submitted batch job 61234`

Sekarang cek status job tersebut:
```bash
squeue -u $USER
```

### Kemungkinan yang Terjadi Saat Anda Mengecek `squeue` & Log:

1. **Kemungkinan 1: Status `PD` (*Pending*)**
   - Artinya job sedang mengantre GPU di SLURM. Tunggu beberapa saat, lalu cek lagi dengan `squeue -u $USER` sampai statusnya berubah menjadi `R` (*Running*).
2. **Kemungkinan 2: Status `R` (*Running*)**
   - Artinya job sedang berjalan. Pantau log-nya secara langsung:
     ```bash
     tail -f ragas_gemma4_26b_61234.log
     ```
     *(Tekan `Ctrl + C` kapan saja untuk keluar dari tampilan log tanpa mematikan job).*
3. **Kemungkinan 3: Job Selesai dengan Sukses**
   - Di bagian akhir log muncul tulisan:
     `[SELESAI] Evaluasi RAGAS Gemma4:26B (think:false) selesai. Hasil tersimpan di: output_test/`
   - Cek apakah 5 file CSV hasil uji coba sudah terbentuk:
     ```bash
     ls -lh output_test/naive_gemma4_26b/
     ```
   - Jika ke-5 file CSV sudah ada, hapus folder uji coba `output_test` agar rapi, lalu lanjut ke **Tahap 6**:
     ```bash
     rm -rf output_test
     ```
4. **Kemungkinan 4: Jika di log muncul error `ModuleNotFoundError: No module named ...`**
   - Jalankan instalasi library yang kurang ke `lightrag_env` menggunakan `sbatch`:
     ```bash
     sbatch --account=student --partition=a100-short --qos=a100_1gpu --gres=gpu:1 --wrap="source ~/miniconda3/etc/profile.d/conda.sh && conda activate lightrag_env && pip install pandas numpy requests tqdm"
     ```
     Tunggu selesai, lalu ulangi uji coba 2 baris di atas.

---

## TAHAP 6: Menjalankan Evaluasi 100 Baris Penuh Per Model via `sbatch`

Setelah uji coba 2 baris berhasil, sekarang jalankan evaluasi penuh (100 baris `naive` dan 100 baris `federated`) secara terpisah untuk masing-masing model menggunakan `sbatch`:

### 1. Evaluasi Model OpenAI GPT-4o (`sbatch_gpt4o.sbatch`)
Set dulu `OPENAI_API_KEY` Anda di terminal, lalu submit dengan `--export=ALL` supaya variabel API key diteruskan ke dalam job SLURM:

```bash
export OPENAI_API_KEY="sk-proj-xxxxxxxxxxxxxxxxxxxxxxxx"

# Cara A: Jalankan kedua dataset (naive & federated) untuk GPT-4o dalam 1 job sbatch
sbatch --export=ALL sbatch_gpt4o.sbatch

# Cara B (Opsional): Jika ingin memecah Naive dan Federated menjadi 2 job sbatch terpisah
sbatch --export=ALL sbatch_gpt4o.sbatch naive
sbatch --export=ALL sbatch_gpt4o.sbatch federated
```

### 2. Evaluasi Model Gemma4:26B `think:false` (`sbatch_gemma4_26b.sbatch`)
```bash
# Cara A: Jalankan kedua dataset (naive & federated) untuk Gemma4:26B dalam 1 job sbatch
sbatch sbatch_gemma4_26b.sbatch

# Cara B (Opsional): Jika ingin memecah Naive dan Federated menjadi 2 job sbatch terpisah
sbatch sbatch_gemma4_26b.sbatch naive
sbatch sbatch_gemma4_26b.sbatch federated
```
*(Catat nomor Job ID yang keluar untuk `sbatch_gemma4_26b.sbatch`, misalnya `61240`).*

### 3. Evaluasi Model Gemma4:31B `think:false` (`sbatch_gemma4_31b.sbatch`)
Karena `gemma4:26b` dan `gemma4:31b` sama-sama memakai server Ollama bersama (`mahoni01:11435`), gunakan fitur `--dependency=afterok:<JOB_ID_26B>` supaya SLURM otomatis menjalankan `gemma4:31b` tepat setelah job `gemma4:26b` selesai (tidak rebutan VRAM dan tidak perlu Anda tunggui manual):

```bash
# Ganti 61240 dengan nomor Job ID sbatch_gemma4_26b.sbatch Anda
sbatch --dependency=afterok:61240 sbatch_gemma4_31b.sbatch
```
*(Atau jika job `gemma4:26b` sudah selesai lebih dulu, Anda cukup menjalankan `sbatch sbatch_gemma4_31b.sbatch` tanpa `--dependency`).*

---

## TAHAP 7: Memantau Progres & Penanganan Jika Terkena Batas Waktu (*Time Limit*)

### 1. Memantau Log Masing-Masing Model
```bash
# Cek daftar job yang sedang jalan / mengantre
squeue -u $USER

# Lihat log real-time per model
tail -f ragas_gpt4o_<JOB_ID>.log
tail -f ragas_gemma4_26b_<JOB_ID>.log
tail -f ragas_gemma4_31b_<JOB_ID>.log
```

### 2. Bagaimana Jika Job Berhenti Sebelum 100 Baris Selesai (Misal Terkena Time Limit `a100-short`)?
- Script `run_ragas_eval.py` menyimpan *checkpoint* ke file CSV **setiap kali 1 baris selesai dievaluasi**.
- Jika suatu job berhenti saat baru menyelesaikan misalnya 65 dari 100 baris, **cukup submit ulang perintah `sbatch` yang sama**:
  ```bash
  sbatch sbatch_gemma4_26b.sbatch
  ```
- Script akan otomatis mendeteksi file CSV yang sudah ada dan melanjutkan dari baris ke-66 (`[RESUME] Melanjutkan dari baris ke-65/100`) tanpa mengulang dari awal!

---

## TAHAP 8: Memeriksa Hasil Akhir & Mengunduh Output ke Laptop

### 1. Cek Ringkasan Skor di HPC
Setelah semua job selesai, cek hasil ringkasan rata-rata skor ketiganya:
```bash
head -n 10 output/*/*_summary.csv
```
Pastikan semua memiliki `N_Rows = 100` dan `N_Scored = 100`.

Di dalam folder `output/` akan tersedia 6 subfolder lengkap:
- `output/naive_gpt4o/` & `output/federated_gpt4o/`
- `output/naive_gemma4_26b/` & `output/federated_gemma4_26b/`
- `output/naive_gemma4_31b/` & `output/federated_gemma4_31b/`

Masing-masing subfolder berisi **5 file CSV**:
1. `faithfulness_perikanan_<system>_<judge>.csv` *(sesuai `contoh_output/` + reasoning)*
2. `context_recall_perikanan_<system>_<judge>.csv` *(sesuai `contoh_output/` + reasoning)*
3. `answer_correctness_perikanan_<system>_<judge>.csv` *(sesuai `contoh_output/` + reasoning)*
4. `perikanan_<system>_eval_<judge>judge.csv` *(format gabungan lengkap)*
5. `perikanan_<system>_eval_<judge>judge_summary.csv` *(ringkasan skor rata-rata)*

### 2. Cara Download Hasil (`output/`) dari HPC ke Laptop Windows

Pilih cara yang paling mudah di tempat Anda:
- **Cara 1 (Jika memakai VS Code Remote-SSH / MobaXterm):**
  Kompres dulu folder `output/` di terminal HPC:
  ```bash
  cd ~/task/ragas_eval
  tar -czvf hasil_ragas_output.tar.gz output/
  ```
  Lalu klik kanan file `hasil_ragas_output.tar.gz` di panel kiri VS Code -> klik **Download...**.
- **Cara 2 (Jika memakai `scp` dari PowerShell laptop):**
  ```powershell
  scp -r pharjawirya@<alamat-hpc>:~/task/ragas_eval/output "d:\magang brin\ragas_eval\"
  ```
- **Cara 3 (Jika lewat Base64 `.b64` dari HPC ke Laptop):**
  ```bash
  cd ~/task/ragas_eval
  tar -cJf - output/ | base64 > hasil_ragas_output.b64
  ```
  Buka file `hasil_ragas_output.b64`, copy-paste ke laptop Anda, lalu ekstrak.
