#!/bin/bash
#SBATCH --job-name=ragas_gemma4_26b
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=ragas_gemma4_26b_%j.log

# ==============================================================================
# SLURM Batch Script Khusus Model 2: Ollama Gemma4:26B (think: false)
#
# Cara menjalankan di HPC (via sbatch):
#   sbatch sbatch_gemma4_26b.sbatch
#
# Opsional: Pilih dataset tertentu ('naive', 'federated', atau 'all') & max rows:
#   sbatch sbatch_gemma4_26b.sbatch naive
#   sbatch sbatch_gemma4_26b.sbatch federated
#   sbatch sbatch_gemma4_26b.sbatch naive 2 output_test   # Uji coba 2 baris via sbatch
# ==============================================================================

set -e

DATASET_ARG="${1:-${DATASET:-all}}"
MAX_ROWS_ARG="${2:-${MAX_ROWS:-}}"
OUTPUT_DIR_ARG="${3:-${OUTPUT_DIR:-output}}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p "$OUTPUT_DIR_ARG"

[ -f "$HOME/.bashrc" ] && source "$HOME/.bashrc"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate lightrag_env

# Hubungkan ke Server Ollama Bersama di HPC (mahoni01:11435) dari Compute Node
if ! curl -s "http://127.0.0.1:11435/api/tags" >/dev/null 2>&1; then
    echo "[INFO] Membuka SSH tunnel ke server Ollama bersama di mahoni01:11435..."
    ssh -f -N -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -L 11435:127.0.0.1:11435 mahoni01 || true
    sleep 3
fi
export OLLAMA_HOST="http://127.0.0.1:11435"

# Pastikan model gemma4:26b & bge-m3 tersedia di Ollama (dijalankan di dalam job sbatch)
for MODEL_NAME in "gemma4:26b" "bge-m3:latest"; do
    if ! curl -s "$OLLAMA_HOST/api/tags" | grep -q "$MODEL_NAME"; then
        echo "[INFO] Mengunduh model $MODEL_NAME ke Ollama ($OLLAMA_HOST)..."
        OLLAMA_HOST="$OLLAMA_HOST" ollama pull "$MODEL_NAME" || true
    fi
done

EXTRA_FLAGS=""
if [ -n "$MAX_ROWS_ARG" ]; then
    EXTRA_FLAGS="--max-rows $MAX_ROWS_ARG"
fi

echo "=================================================================="
echo "[SLURM JOB: $SLURM_JOB_ID] Evaluasi RAGAS dengan Gemma4:26B (think:false)"
echo "  Dataset     : $DATASET_ARG"
echo "  Ollama Host : $OLLAMA_HOST"
echo "  Max Rows    : ${MAX_ROWS_ARG:-SEMUA (100 baris)}"
echo "  Output Dir  : $OUTPUT_DIR_ARG"
echo "=================================================================="

python run_ragas_eval.py \
    --dataset "$DATASET_ARG" \
    --judge "gemma4:26b" \
    --ollama-host "$OLLAMA_HOST" \
    --output-dir "$OUTPUT_DIR_ARG" \
    $EXTRA_FLAGS

echo "[SELESAI] Evaluasi RAGAS Gemma4:26B (think:false) selesai. Hasil tersimpan di: $OUTPUT_DIR_ARG/"
