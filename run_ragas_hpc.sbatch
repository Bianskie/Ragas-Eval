#!/bin/bash
#SBATCH --job-name=ragas_perikanan_eval
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=ragas_eval_%j.log

# ==============================================================================
# SLURM Batch Script Universal (Bisa Per-Model / Per-Dataset via Argumen sbatch)
#
# Contoh Pemakaian (Semua via sbatch, TIDAK dijalankan langsung di login node):
#   1) Jalankan spesifik 1 model untuk semua dataset (naive & federated):
#      sbatch --export=ALL run_ragas_hpc.sbatch gpt-4o all
#      sbatch run_ragas_hpc.sbatch gemma4:26b all
#      sbatch run_ragas_hpc.sbatch gemma4:31b all
#
#   2) Jalankan spesifik 1 model & 1 dataset tertentu:
#      sbatch run_ragas_hpc.sbatch gemma4:26b naive
#      sbatch run_ragas_hpc.sbatch gemma4:26b federated
#
#   3) Uji coba cepat (smoke test 2 baris) via sbatch:
#      sbatch run_ragas_hpc.sbatch gemma4:26b naive 2 output_test
#
#   4) Jalankan semua model berurutan dalam 1 job:
#      sbatch --export=ALL run_ragas_hpc.sbatch all all
# ==============================================================================

set -e

JUDGE_ARG="${1:-${JUDGE:-all}}"
DATASET_ARG="${2:-${DATASET:-all}}"
MAX_ROWS_ARG="${3:-${MAX_ROWS:-}}"
OUTPUT_DIR_ARG="${4:-${OUTPUT_DIR:-output}}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p "$OUTPUT_DIR_ARG"

[ -f "$HOME/.bashrc" ] && source "$HOME/.bashrc"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate lightrag_env

# Jika menggunakan model Ollama, buka koneksi ke mahoni01:11435 dari Compute Node
if [ "$JUDGE_ARG" != "gpt-4o" ]; then
    if ! curl -s "http://127.0.0.1:11435/api/tags" >/dev/null 2>&1; then
        echo "[INFO] Membuka SSH tunnel ke server Ollama bersama di mahoni01:11435..."
        ssh -f -N -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -L 11435:127.0.0.1:11435 mahoni01 || true
        sleep 3
    fi
    export OLLAMA_HOST="http://127.0.0.1:11435"

    if [ "$JUDGE_ARG" = "gemma4:26b" ] || [ "$JUDGE_ARG" = "all" ]; then
        if ! curl -s "$OLLAMA_HOST/api/tags" | grep -q "gemma4:26b"; then
            echo "[INFO] Mengunduh model gemma4:26b ke Ollama..."
            OLLAMA_HOST="$OLLAMA_HOST" ollama pull gemma4:26b || true
        fi
    fi

    if [ "$JUDGE_ARG" = "gemma4:31b" ] || [ "$JUDGE_ARG" = "all" ]; then
        if ! curl -s "$OLLAMA_HOST/api/tags" | grep -q "gemma4:31b"; then
            echo "[INFO] Mengunduh model gemma4:31b ke Ollama..."
            OLLAMA_HOST="$OLLAMA_HOST" ollama pull gemma4:31b || true
        fi
    fi

    if ! curl -s "$OLLAMA_HOST/api/tags" | grep -q "bge-m3"; then
        echo "[INFO] Mengunduh model embedding bge-m3:latest ke Ollama..."
        OLLAMA_HOST="$OLLAMA_HOST" ollama pull bge-m3:latest || true
    fi
fi

EXTRA_FLAGS=""
if [ -n "$MAX_ROWS_ARG" ]; then
    EXTRA_FLAGS="--max-rows $MAX_ROWS_ARG"
fi

echo "=================================================================="
echo "[SLURM JOB: $SLURM_JOB_ID] Evaluasi RAGAS Scenario-Perikanan-QA"
echo "  Judge Model : $JUDGE_ARG"
echo "  Dataset     : $DATASET_ARG"
echo "  Max Rows    : ${MAX_ROWS_ARG:-SEMUA (100 baris)}"
echo "  Output Dir  : $OUTPUT_DIR_ARG"
echo "=================================================================="

python run_ragas_eval.py \
    --dataset "$DATASET_ARG" \
    --judge "$JUDGE_ARG" \
    --ollama-host "${OLLAMA_HOST:-http://127.0.0.1:11435}" \
    --output-dir "$OUTPUT_DIR_ARG" \
    $EXTRA_FLAGS

echo "=================================================================="
echo "[SELESAI] Hasil evaluasi RAGAS + Reasoning tersimpan di: $OUTPUT_DIR_ARG/"
echo "=================================================================="
