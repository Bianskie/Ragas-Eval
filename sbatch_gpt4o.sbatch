#!/bin/bash
#SBATCH --job-name=ragas_gpt4o
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=ragas_gpt4o_%j.log

# ==============================================================================
# SLURM Batch Script Khusus Model 1: OpenAI GPT-4o
#
# Cara menjalankan di HPC (via sbatch):
#   export OPENAI_API_KEY="sk-proj-..."
#   sbatch --export=ALL sbatch_gpt4o.sbatch
#
# Opsional: Pilih dataset tertentu ('naive', 'federated', atau 'all') & max rows:
#   sbatch --export=ALL sbatch_gpt4o.sbatch naive
#   sbatch --export=ALL sbatch_gpt4o.sbatch federated
#   sbatch --export=ALL sbatch_gpt4o.sbatch all 2     # Uji coba 2 baris via sbatch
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

if [ -z "$OPENAI_API_KEY" ]; then
    echo "[ERROR] OPENAI_API_KEY belum di-set!"
    echo "Jalankan terlebih dahulu: export OPENAI_API_KEY='sk-...' lalu submit dengan: sbatch --export=ALL sbatch_gpt4o.sbatch"
    exit 1
fi

EXTRA_FLAGS=""
if [ -n "$MAX_ROWS_ARG" ]; then
    EXTRA_FLAGS="--max-rows $MAX_ROWS_ARG"
fi

echo "=================================================================="
echo "[SLURM JOB: $SLURM_JOB_ID] Evaluasi RAGAS dengan OpenAI GPT-4o"
echo "  Dataset    : $DATASET_ARG"
echo "  Max Rows   : ${MAX_ROWS_ARG:-SEMUA (100 baris)}"
echo "  Output Dir : $OUTPUT_DIR_ARG"
echo "=================================================================="

python run_ragas_eval.py \
    --dataset "$DATASET_ARG" \
    --judge "gpt-4o" \
    --output-dir "$OUTPUT_DIR_ARG" \
    $EXTRA_FLAGS

echo "[SELESAI] Evaluasi RAGAS GPT-4o selesai. Hasil tersimpan di: $OUTPUT_DIR_ARG/"
