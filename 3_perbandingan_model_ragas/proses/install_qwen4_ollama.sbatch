#!/bin/bash
#SBATCH --job-name=install_qwen4
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=3_perbandingan_model_ragas/hasil/install_qwen4_%j.log

# ==============================================================================
# SLURM Batch Script: Unduh / Install Model Qwen 4 Lokal ke Direktori Ollama HPC
#
# Direktori Model Ollama (tempat model Gemma lokal disimpan):
#   $HOME/task/lightrag_proses/models
#
# Binary Ollama:
#   $HOME/ollama_local/bin (fallback: $HOME/bin)
#
# Argumen Posisional:
#   $1 = QWEN_MODEL_TAG : tag model Ollama yang ingin diunduh (default: qwen4:latest)
#                         Contoh lain: qwen4:14b, qwen4:32b, qwen3:32b
#
# Contoh Pemakaian di HPC (dari root folder ragas_eval):
#   1) Install tag default (qwen4:latest):
#      sbatch 3_perbandingan_model_ragas/proses/install_qwen4_ollama.sbatch
#
#   2) Install tag spesifik (misal qwen4:32b):
#      sbatch 3_perbandingan_model_ragas/proses/install_qwen4_ollama.sbatch qwen4:32b
# ==============================================================================

set -e

QWEN_TAG="${1:-qwen4:latest}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p 3_perbandingan_model_ragas/hasil
mkdir -p "$HOME/task/lightrag_proses/models"

# 1. Aktifkan PATH Ollama lokal
[ -f "$HOME/.bashrc" ] && source "$HOME/.bashrc"
export PATH="$HOME/ollama_local/bin:$HOME/bin:$PATH"

export OLLAMA_MODELS="$HOME/task/lightrag_proses/models"
PORT=$((11600 + (${SLURM_JOB_ID:-100} % 1000)))
export OLLAMA_HOST="http://127.0.0.1:$PORT"

echo "=================================================================="
echo "[INFO] Job ID        : ${SLURM_JOB_ID:-local}"
echo "[INFO] Binary Ollama : $(which ollama)"
echo "[INFO] Versi Ollama  : $(ollama --version)"
echo "[INFO] OLLAMA_MODELS : $OLLAMA_MODELS"
echo "[INFO] Target Model  : $QWEN_TAG"
echo "[INFO] Ollama Host   : $OLLAMA_HOST"
echo "=================================================================="

# 2. Nyalakan server Ollama lokal sementara di compute node
OLLAMA_HOST="127.0.0.1:$PORT" ollama serve >"/tmp/ollama_install_${SLURM_JOB_ID:-local}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null || true' EXIT

for i in $(seq 1 30); do
    if curl -sf "$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then
        echo "[INFO] Server Ollama siap di $OLLAMA_HOST"
        break
    fi
    sleep 1
done

echo ""
echo "=== [SEBELUM INSTALL] Daftar Model di $OLLAMA_MODELS ==="
OLLAMA_HOST="$OLLAMA_HOST" ollama list || true

echo ""
echo "=== [PROSES] Mengunduh $QWEN_TAG ke $OLLAMA_MODELS ==="
OLLAMA_HOST="$OLLAMA_HOST" ollama pull "$QWEN_TAG"

echo ""
echo "=== [SESUDAH INSTALL] Daftar Model di $OLLAMA_MODELS ==="
OLLAMA_HOST="$OLLAMA_HOST" ollama list
echo ""
echo "[INFO] Total ukuran folder model:"
du -sh "$OLLAMA_MODELS"
echo "=================================================================="
echo "[SELESAI] Model $QWEN_TAG berhasil terpasang di $OLLAMA_MODELS!"
echo "=================================================================="
