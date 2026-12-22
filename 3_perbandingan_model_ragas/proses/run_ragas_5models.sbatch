#!/bin/bash
#SBATCH --job-name=ragas_5models
#SBATCH --account=student
#SBATCH --partition=a100-long
#SBATCH --qos=a100_1gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=3_perbandingan_model_ragas/hasil/ragas_5models_%j.log

# ==============================================================================
# SLURM Batch Script: Evaluasi RAGAS 5 Model LLM Judge (Tahap 3)
#
# 5 Model LLM Judge:
#   1. gpt-4o       (OpenAI API — butuh env OPENAI_API_KEY)
#   2. gemma3:12b   (Ollama lokal)
#   3. gemma4:26b   (Ollama lokal, think: false)
#   4. gemma4:31b   (Ollama lokal, think: false)
#   5. qwen4        (Ollama lokal, think: false — default tag: qwen4:latest)
#
# Embedding SERAGAM untuk semua 5 model: bge-m3:latest (via Ollama lokal)
#
# Argumen Posisional:
#   $1 = JUDGE       : all | gpt-4o | gemma3:12b | gemma4:26b | gemma4:31b | qwen4
#                      (default: all)
#   $2 = CSV_INPUT   : path CSV input (default: 3_perbandingan_model_ragas/input/perikanan_federated_eval_gemma3judge.csv)
#   $3 = MAX_ROWS    : batas baris uji coba (kosongkan = semua 100 baris)
#   $4 = OUTPUT_DIR  : direktori hasil (default: 3_perbandingan_model_ragas/hasil)
#   $5 = QWEN4_MODEL : tag Ollama Qwen 4 lokal (default: qwen4:latest)
#
# Contoh Pemakaian di HPC (jalankan dari root repo ragas_eval):
#   1) Jalankan SEMUA 5 model sekaligus pada data Federated (100 baris):
#      export OPENAI_API_KEY="sk-..."
#      sbatch --export=ALL 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch all
#
#   2) Jalankan PER MODEL secara paralel (disarankan agar selesai lebih cepat!):
#      sbatch --export=ALL 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch gpt-4o
#      sbatch 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch gemma3:12b
#      sbatch 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch gemma4:26b
#      sbatch 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch gemma4:31b
#      sbatch 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch qwen4
#
#   3) Uji cepat 3 baris untuk Qwen 4 dengan tag Ollama spesifik:
#      sbatch 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch qwen4 "" 3 "" "qwen4:32b"
# ==============================================================================

set -e

JUDGE="${1:-all}"
CSV_IN="${2:-3_perbandingan_model_ragas/input/perikanan_federated_eval_gemma3judge.csv}"
MAX_ROWS_ARG="${3:-}"
OUT_DIR="${4:-3_perbandingan_model_ragas/hasil}"
QWEN_TAG="${5:-${QWEN4_MODEL:-qwen4:latest}}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p "$OUT_DIR"

# 1. Aktifkan Environment Conda & PATH Ollama Lokal
[ -f "$HOME/.bashrc" ] && source "$HOME/.bashrc"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate lightrag_env
export PATH="$HOME/ollama_local/bin:$HOME/bin:$PATH"

export QWEN4_MODEL="$QWEN_TAG"
export EMBED_MODEL="bge-m3:latest"

# 2. Nyalakan Ollama Lokal di Compute Node A100 (Port Dinamis Anti-Collision)
export OLLAMA_MODELS="$HOME/task/lightrag_proses/models"
PORT=$((11600 + (${SLURM_JOB_ID:-100} % 1000)))
export OLLAMA_HOST="http://127.0.0.1:$PORT"

echo "=================================================================="
echo "[INFO] Job ID        : ${SLURM_JOB_ID:-local}"
echo "[INFO] Judge         : $JUDGE"
echo "[INFO] CSV Input     : $CSV_IN"
echo "[INFO] Output Dir    : $OUT_DIR"
echo "[INFO] Qwen4 Tag     : $QWEN4_MODEL"
echo "[INFO] Ollama Host   : $OLLAMA_HOST"
echo "[INFO] Ollama Models : $OLLAMA_MODELS"
echo "=================================================================="

OLLAMA_HOST="127.0.0.1:$PORT" ollama serve >"/tmp/ollama_ragas_${SLURM_JOB_ID:-local}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null || true' EXIT

for i in $(seq 1 30); do
    if curl -sf "$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then
        echo "[INFO] Server Ollama siap di $OLLAMA_HOST"
        break
    fi
    sleep 1
done

# 3. Pastikan model embedding bge-m3:latest dan model LLM lokal tersedia
ensure_ollama_model() {
    local model_name="$1"
    if ! curl -s "$OLLAMA_HOST/api/tags" | grep -q "\"$model_name\""; then
        echo "[INFO] Mengunduh model Ollama: $model_name ..."
        OLLAMA_HOST="$OLLAMA_HOST" ollama pull "$model_name"
    else
        echo "[INFO] Model Ollama sudah tersedia: $model_name"
    fi
}

ensure_ollama_model "$EMBED_MODEL"

case "$JUDGE" in
    all)
        ensure_ollama_model "gemma3:12b"
        ensure_ollama_model "gemma4:26b"
        ensure_ollama_model "gemma4:31b"
        ensure_ollama_model "$QWEN4_MODEL"
        ;;
    gemma3:12b|gemma4:26b|gemma4:31b)
        ensure_ollama_model "$JUDGE"
        ;;
    qwen4)
        ensure_ollama_model "$QWEN4_MODEL"
        ;;
    gpt-4o)
        if [ -z "${OPENAI_API_KEY:-}" ]; then
            echo "[ERROR] OPENAI_API_KEY belum di-set! Jalankan: export OPENAI_API_KEY='sk-...' lalu sbatch --export=ALL ..."
            exit 1
        fi
        ;;
esac

# 4. Jalankan Evaluator RAGAS 5-Model
EXTRA_FLAGS=""
if [ -n "$MAX_ROWS_ARG" ]; then
    EXTRA_FLAGS="--max-rows $MAX_ROWS_ARG"
fi

echo "=== [TAHAP 3] Mulai Evaluasi RAGAS (Judge: $JUDGE) ==="
python 3_perbandingan_model_ragas/proses/run_ragas_5models.py \
    --csv "$CSV_IN" \
    --judge "$JUDGE" \
    --qwen-model "$QWEN4_MODEL" \
    --ollama-host "$OLLAMA_HOST" \
    --embed-provider ollama \
    --embed-model "$EMBED_MODEL" \
    --num-ctx 16384 \
    --batch-chars 24000 \
    --overlap-chunks 1 \
    --run-suffix "5models" \
    --output-dir "$OUT_DIR" \
    $EXTRA_FLAGS

echo "=== [SELESAI] Evaluasi RAGAS 5-Model ($JUDGE) Selesai! Output di: $OUT_DIR ==="
