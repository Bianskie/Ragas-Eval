# Evaluasi RAGAS — Scenario Perikanan QA (4-Tahap Pipeline)

Repositori ini berisi pipeline evaluasi RAGAS beserta ekstraksi reasoning per metrik (`Faithfulness`, `Answer Relevancy`, `Context Recall`, `Answer Correctness`) untuk domain Hukum Perikanan Indonesia.

---

## Struktur Direktori (4 Tahap)

Setiap tahap memiliki 3 sub-folder standar: `input/`, `proses/`, dan `hasil/`.

```text
ragas_eval/
├── 1_pengujian_ragas/               # Tahap 1: Baseline evaluasi RAGAS awal
│   ├── input/                       # Dataset baseline (federated & naive)
│   ├── proses/                      # run_ragas_eval.py & skrip sbatch awal
│   └── hasil/                       # Hasil evaluasi baseline
│
├── 2_penyesuaian_ragas/             # Tahap 2: Penyesuaian anti-halusinasi (V1 Map-Reduce & V2 Hybrid Verbatim)
│   ├── input/                       # Dataset uji federated
│   ├── proses/                      # run_ragas_eval_adjust_v2.py, buat_rekap.py, README_ADJUST.md
│   └── hasil/                       # Hasil adjustment V1 & V2
│
├── 3_perbandingan_model_ragas/      # Tahap 3: Perbandingan 5 Model LLM Judge pada Data Federated
│   ├── input/                       # perikanan_federated_eval_gemma3judge.csv (default)
│   ├── proses/                      # run_ragas_5models.py & run_ragas_5models.sbatch
│   └── hasil/                       # Output evaluasi 5 model LLM judge
│
├── 4_ragas_untuk_lightrag/          # Tahap 4: Evaluasi RAGAS 5-Model untuk Output LightRAG 2-Lapis
│   ├── input/                       # Tempatkan hasil_query_lightrag_2lapis.csv di sini
│   ├── proses/                      # run_ragas_lightrag_5models.sbatch
│   └── hasil/                       # Output evaluasi LightRAG 2-Lapis
│
└── contoh_output/                   # Referensi format output & reasoning RAGAS
```

---

## 5 Model LLM Judge (Tahap 3 & Tahap 4)

Seluruh model menggunakan embedding **seragam** `bge-m3:latest` (via Ollama lokal) agar skor `Answer Relevancy` dan `Answer Correctness` adil lintas model:

| No | Argumen `--judge` | Provider | Konfigurasi |
|---|---|---|---|
| 1 | `gpt-4o` | OpenAI API | Membutuhkan `OPENAI_API_KEY` |
| 2 | `gemma3:12b` | Ollama Lokal | Non-thinking |
| 3 | `gemma4:26b` | Ollama Lokal | `think: false` |
| 4 | `gemma4:31b` | Ollama Lokal | `think: false` |
| 5 | `qwen4` | Ollama Lokal | `think: false` (default tag `qwen4:latest`, bisa diubah via `--qwen-model` / argumen `$5`) |

---

## Cara Menjalankan di HPC (SLURM `sbatch`)

Jalankan seluruh perintah berikut dari root direktori `ragas_eval` di HPC (partisi `a100-long`, 1 GPU A100, Ollama lokal otomatis menyala di compute node dengan port dinamis).

### 1. Evaluasi Tahap 3 (Data Federated — Default)

**Opsi A — Jalankan per model secara paralel (disarankan agar lebih cepat):**
```bash
# Untuk OpenAI GPT-4o (wajib export API key dulu)
export OPENAI_API_KEY="sk-..."
sbatch --export=ALL 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch gpt-4o

# Untuk 4 model Ollama lokal (Gemma 3:12B, Gemma 4:26B, Gemma 4:31B, Qwen 4)
sbatch 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch gemma3:12b
sbatch 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch gemma4:26b
sbatch 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch gemma4:31b
sbatch 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch qwen4
```

**Opsi B — Jalankan semua 5 model sekaligus dalam 1 job:**
```bash
export OPENAI_API_KEY="sk-..."
sbatch --export=ALL 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch all
```

**Opsi C — Uji cepat 3 baris / ganti tag Ollama Qwen 4 (misal `qwen4:32b`):**
```bash
sbatch 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch qwen4 "" 3 "" "qwen4:32b"
```

### 2. Evaluasi Tahap 4 (Setelah CSV LightRAG 2-Lapis Tersedia)

Salin `hasil_query_lightrag_2lapis.csv` ke `4_ragas_untuk_lightrag/input/`, lalu jalankan:
```bash
export OPENAI_API_KEY="sk-..."
sbatch --export=ALL 4_ragas_untuk_lightrag/proses/run_ragas_lightrag_5models.sbatch all
```
