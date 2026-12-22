#!/bin/bash
#SBATCH --job-name=ragas_adjust_v2
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=ragas_adjust_v2_%j.log

# ==============================================================================
# SLURM Batch Script: Evaluasi RAGAS Adjusted (Map-Reduce + Unified BGE-M3)
#
# Lokasi Kerja HPC  : ~/task/ragas_task
# Output Default HPC: ~/task/ragas_task/hasil/hasil_adjust/
#                     (otomatis dibuat dengan `mkdir -p "$OUTPUT_DIR_ARG"`)
#
# Argumen Posisional (semua opsional):
#   $1 = JUDGE      : gpt-4o | gemma3:12b | gemma4:26b | gemma4:31b | all (default: all)
#   $2 = DATASET    : federated | naive | all (default: federated)
#   $3 = MAX_ROWS   : angka batas baris untuk uji coba (kosongkan = semua 100 baris)
#   $4 = OUTPUT_DIR : direktori tujuan hasil (default: hasil/hasil_adjust)
#
# Contoh Pemakaian di HPC (100% via sbatch):
#   1) Uji coba 2 baris (smoke test) ke folder sementara:
#      sbatch run_ragas_adjust.sbatch gemma4:26b federated 2 hasil/hasil_adjust_test
#
#   2) Jalankan per model secara terpisah (100 baris penuh):
#      export OPENAI_API_KEY="sk-proj-..."
#      sbatch --export=ALL run_ragas_adjust.sbatch gpt-4o federated
#      sbatch run_ragas_adjust.sbatch gemma3:12b federated
#      sbatch run_ragas_adjust.sbatch gemma4:26b federated
#      sbatch run_ragas_adjust.sbatch gemma4:31b federated
#
#   3) Jalankan berurutan otomatis pakai SLURM dependency (anti rebutan VRAM):
#      J1=$(sbatch --parsable run_ragas_adjust.sbatch gemma3:12b federated)
#      J2=$(sbatch --parsable --dependency=afterok:$J1 run_ragas_adjust.sbatch gemma4:26b federated)
#      sbatch --dependency=afterok:$J2 run_ragas_adjust.sbatch gemma4:31b federated
#
#   4) Jalankan semua 4 model sekaligus dalam 1 job:
#      export OPENAI_API_KEY="sk-proj-..."
#      sbatch --export=ALL run_ragas_adjust.sbatch all federated
# ==============================================================================

set -e

JUDGE_ARG="${1:-${JUDGE:-all}}"
DATASET_ARG="${2:-${DATASET:-federated}}"
MAX_ROWS_ARG="${3:-${MAX_ROWS:-}}"
OUTPUT_DIR_ARG="${4:-${OUTPUT_DIR:-hasil/hasil_adjust_v2}}"

NUM_CTX_VAL="${NUM_CTX:-16384}"
BATCH_CHARS_VAL="${BATCH_CHARS:-24000}"
OVERLAP_CHUNKS_VAL="${OVERLAP_CHUNKS:-1}"
RUN_SUFFIX_VAL="${RUN_SUFFIX:-adjusted_v2}"
EMBED_PROVIDER_VAL="${EMBED_PROVIDER:-ollama}"
EMBED_MODEL_VAL="${EMBED_MODEL:-bge-m3:latest}"

# 1. Pindah ke direktori submit SLURM (default: ~/task/ragas_task) & buat folder output
cd "${SLURM_SUBMIT_DIR:-$HOME/task/ragas_task}"
mkdir -p "$OUTPUT_DIR_ARG"

# 2. Aktifkan Environment Conda & PATH binary Ollama (~bin/ollama)
[ -f "$HOME/.bashrc" ] && source "$HOME/.bashrc"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate lightrag_env
export PATH="$HOME/bin:$PATH"

# 3. Validasi cepat jika memilih gpt-4o secara spesifik tanpa OPENAI_API_KEY
if [ "$JUDGE_ARG" = "gpt-4o" ] && [ -z "$OPENAI_API_KEY" ]; then
    echo "[ERROR] OPENAI_API_KEY belum di-set!"
    echo "Jalankan: export OPENAI_API_KEY='sk-...' lalu submit dengan: sbatch --export=ALL run_ragas_adjust.sbatch gpt-4o $DATASET_ARG"
    exit 1
fi

# 4. Hubungkan ke Server Ollama Bersama (mahoni01:11435) — WAJIB UNTUK SEMUA MODEL
#    Termasuk gpt-4o, karena versi adjusted memakai embedding seragam `bge-m3:latest` via Ollama!
export OLLAMA_HOST="http://127.0.0.1:11435"

if ! curl -s "$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then
    echo "[INFO] Membuka SSH tunnel ke server Ollama bersama di mahoni01:11435..."
    ssh -f -N -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -L 11435:127.0.0.1:11435 mahoni01 || true
    sleep 3
fi

# Fallback: Jika mahoni01:11435 tidak aktif, nyalakan Ollama lokal di compute node
if ! curl -s "$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then
    if command -v ollama >/dev/null 2>&1; then
        echo "[INFO] mahoni01:11435 tidak merespons. Menyalakan Ollama lokal di compute node (127.0.0.1:11435)..."
        OLLAMA_HOST=127.0.0.1:11435 ollama serve >/dev/null 2>&1 &
        sleep 5
    else
        echo "[ERROR] Tidak dapat terhubung ke $OLLAMA_HOST dan binary 'ollama' tidak ditemukan di PATH."
        exit 1
    fi
fi

# 5. Pastikan model embedding seragam (`bge-m3:latest`) & LLM Ollama yang dipilih tersedia
ensure_ollama_model() {
    local model_name="$1"
    if ! curl -s "$OLLAMA_HOST/api/tags" | grep -q "${model_name}"; then
        echo "[INFO] Model '$model_name' belum ditemukan di Ollama. Menjalankan ollama pull..."
        OLLAMA_HOST="$OLLAMA_HOST" ollama pull "$model_name"
    else
        echo "[OK] Model '$model_name' sudah tersedia di Ollama ($OLLAMA_HOST)."
    fi
}

if [ "$EMBED_PROVIDER_VAL" = "ollama" ]; then
    ensure_ollama_model "$EMBED_MODEL_VAL"
fi

if [ "$JUDGE_ARG" = "gemma3:12b" ] || [ "$JUDGE_ARG" = "all" ]; then
    ensure_ollama_model "gemma3:12b"
fi

if [ "$JUDGE_ARG" = "gemma4:26b" ] || [ "$JUDGE_ARG" = "all" ]; then
    ensure_ollama_model "gemma4:26b"
fi

if [ "$JUDGE_ARG" = "gemma4:31b" ] || [ "$JUDGE_ARG" = "all" ]; then
    ensure_ollama_model "gemma4:31b"
fi

# 6. Susun argumen opsional `--max-rows`
EXTRA_FLAGS=""
if [ -n "$MAX_ROWS_ARG" ]; then
    EXTRA_FLAGS="--max-rows $MAX_ROWS_ARG"
fi

echo "=================================================================="
echo "[SLURM JOB: $SLURM_JOB_ID] EVALUASI RAGAS ADJUSTED V2.1 (BG+Q + HYBRID VERBATIM + BGE-M3)"
echo "  Working Dir    : $(pwd)"
echo "  Judge Model    : $JUDGE_ARG"
echo "  Dataset        : $DATASET_ARG"
echo "  Embedding      : $EMBED_PROVIDER_VAL / $EMBED_MODEL_VAL (SERAGAM)"
echo "  Ollama Host    : $OLLAMA_HOST"
echo "  Context Budget : num_ctx=$NUM_CTX_VAL | max_chars=$BATCH_CHARS_VAL (Hybrid Verbatim)"
echo "  Run Suffix     : $RUN_SUFFIX_VAL"
echo "  Max Rows       : ${MAX_ROWS_ARG:-SEMUA (100 baris)}"
echo "  Output Dir HPC : $OUTPUT_DIR_ARG"
echo "=================================================================="

# 7. Jalankan script evaluasi RAGAS versi adjusted (otomatis deteksi lokasi di workspace / HPC)
SCRIPT_PATH="adjust2/run_ragas_eval_adjust_v2.py"
if [ ! -f "$SCRIPT_PATH" ] && [ -f "run_ragas_eval_adjust_v2.py" ]; then
    SCRIPT_PATH="run_ragas_eval_adjust_v2.py"
elif [ ! -f "$SCRIPT_PATH" ]; then
    SCRIPT_PATH="run_ragas_eval.py"
fi

python "$SCRIPT_PATH" \
    --dataset "$DATASET_ARG" \
    --judge "$JUDGE_ARG" \
    --ollama-host "$OLLAMA_HOST" \
    --embed-provider "$EMBED_PROVIDER_VAL" \
    --embed-model "$EMBED_MODEL_VAL" \
    --num-ctx "$NUM_CTX_VAL" \
    --batch-chars "$BATCH_CHARS_VAL" \
    --overlap-chunks "$OVERLAP_CHUNKS_VAL" \
    --run-suffix "$RUN_SUFFIX_VAL" \
    --output-dir "$OUTPUT_DIR_ARG" \
    $EXTRA_FLAGS

echo "=================================================================="
echo "[SELESAI] Hasil Evaluasi RAGAS Adjusted V2.1 tersimpan di: $(pwd)/$OUTPUT_DIR_ARG/"
echo "=================================================================="
