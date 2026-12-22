#!/bin/bash
#SBATCH --job-name=ragas_lightrag_5m
#SBATCH --account=student
#SBATCH --partition=a100-long
#SBATCH --qos=a100_1gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=4_ragas_untuk_lightrag/hasil/ragas_lightrag_5m_%j.log

# ==============================================================================
# SLURM Batch Script: Evaluasi RAGAS 5-Model untuk Output LightRAG 2-Lapis (Tahap 4)
#
# Prasyarat:
#   Salin file CSV keluaran batch query LightRAG 2-Lapis ke:
#   4_ragas_untuk_lightrag/input/hasil_query_lightrag_2lapis.csv
#
# Argumen Posisional:
#   $1 = JUDGE       : all | gpt-4o | gemma3:12b | gemma4:26b | gemma4:31b | qwen4 (default: all)
#   $2 = CSV_INPUT   : default 4_ragas_untuk_lightrag/input/hasil_query_lightrag_2lapis.csv
#   $3 = MAX_ROWS    : batas baris uji coba (kosongkan = semua baris)
#   $4 = QWEN4_MODEL : tag Ollama Qwen 4 lokal (default: qwen4:latest)
#
# Contoh Pemakaian (dari root repo ragas_eval):
#   sbatch --export=ALL 4_ragas_untuk_lightrag/proses/run_ragas_lightrag_5models.sbatch all
#   sbatch 4_ragas_untuk_lightrag/proses/run_ragas_lightrag_5models.sbatch qwen4
# ==============================================================================

set -e

JUDGE="${1:-all}"
CSV_IN="${2:-4_ragas_untuk_lightrag/input/hasil_query_lightrag_2lapis.csv}"
MAX_ROWS_ARG="${3:-}"
QWEN_TAG="${4:-${QWEN4_MODEL:-qwen4:latest}}"
OUT_DIR="4_ragas_untuk_lightrag/hasil"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p "$OUT_DIR"

if [ ! -f "$CSV_IN" ]; then
    echo "[ERROR] File input LightRAG tidak ditemukan: $CSV_IN"
    echo "Salin terlebih dahulu hasil query LightRAG 2-Lapis ke $CSV_IN"
    exit 1
fi

bash 3_perbandingan_model_ragas/proses/run_ragas_5models.sbatch \
    "$JUDGE" \
    "$CSV_IN" \
    "$MAX_ROWS_ARG" \
    "$OUT_DIR" \
    "$QWEN_TAG"
