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
# SLURM Batch Script: Upgrade Ollama Lokal (jika perlu) + Install Qwen 4 di HPC
#
# Direktori Binary Ollama : $HOME/ollama_local/bin/ollama (eksplisit, tidak pakai /bin/ollama)
# Direktori Model Ollama  : $HOME/task/lightrag_proses/models (AMAN, tidak dihapus)
#
# Argumen Posisional:
#   $1 = QWEN_MODEL_TAG : tag model Ollama yang ingin diunduh (default: qwen4:latest)
#   $2 = UPGRADE_MODE   : "auto" (default: skip jika sudah >= v0.40.21), "force", atau "skip"
#
# Contoh Pemakaian di HPC (dari root folder ragas_task / ragas_eval):
#   sbatch 3_perbandingan_model_ragas/proses/install_qwen4_ollama.sbatch
#   sbatch 3_perbandingan_model_ragas/proses/install_qwen4_ollama.sbatch qwen4:32b
# ==============================================================================

set -e

QWEN_TAG="${1:-qwen4:latest}"
UPGRADE_MODE="${2:-auto}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p 3_perbandingan_model_ragas/hasil
mkdir -p "$HOME/task/lightrag_proses/models"
mkdir -p "$HOME/ollama_local"

[ -f "$HOME/.bashrc" ] && source "$HOME/.bashrc"
export PATH="$HOME/ollama_local/bin:$HOME/bin:$PATH"
export OLLAMA_MODELS="$HOME/task/lightrag_proses/models"
OLLAMA_BIN="$HOME/ollama_local/bin/ollama"

CURRENT_VER="0.0.0"
if [ -x "$OLLAMA_BIN" ]; then
    CURRENT_VER=$("$OLLAMA_BIN" --version 2>&1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -n 1 || echo "0.0.0")
fi

echo "=================================================================="
echo "[INFO] Job ID            : ${SLURM_JOB_ID:-local}"
echo "[INFO] OLLAMA_MODELS     : $OLLAMA_MODELS"
echo "[INFO] Target Model      : $QWEN_TAG"
echo "[INFO] OLLAMA_BIN        : $OLLAMA_BIN (versi terdeteksi: v$CURRENT_VER)"
echo "[INFO] command -v ollama : $(command -v ollama 2>/dev/null || echo 'belum ada')"
echo "=================================================================="

# Cek apakah versi lokal sudah >= 0.40.21
NEED_UPGRADE=0
if [ "$UPGRADE_MODE" = "force" ]; then
    NEED_UPGRADE=1
elif [ "$UPGRADE_MODE" = "auto" ]; then
    if [ ! -x "$OLLAMA_BIN" ]; then
        NEED_UPGRADE=1
    elif [ "$(printf '%s\n' "0.40.21" "$CURRENT_VER" | sort -V | head -n 1)" != "0.40.21" ]; then
        NEED_UPGRADE=1
    fi
fi

# 1. Upgrade Ollama lokal hanya jika belum >= v0.40.21 (atau UPGRADE_MODE=force)
if [ "$NEED_UPGRADE" -eq 1 ]; then
    echo ""
    echo "=== [TAHAP 1/2] Meng-upgrade Binary Ollama Lokal di $HOME/ollama_local ==="
    BACKUP_DIR="$HOME/ollama_local_backup_$(date +%Y%m%d_%H%M%S)"
    if [ -d "$HOME/ollama_local/bin" ]; then
        echo "[INFO] Membuat backup Ollama lama ke: $BACKUP_DIR"
        cp -a "$HOME/ollama_local" "$BACKUP_DIR"
    fi

    TMP_DIR="/tmp/ollama_upgrade_${SLURM_JOB_ID:-$$}"
    mkdir -p "$TMP_DIR"

    DL_URL=$(curl -fsSL "https://api.github.com/repos/ollama/ollama/releases/latest" \
        | grep -oE '"browser_download_url":\s*"https://[^"]*ollama-linux-amd64\.(tgz|tar\.zst)"' \
        | sed -E 's/.*"([^"]+)"/\1/' \
        | sort -r | head -n 1 || true)

    if [ -z "$DL_URL" ]; then
        DL_URL="https://ollama.com/download/ollama-linux-amd64.tgz"
    fi
    echo "[INFO] Mengunduh Ollama terbaru dari: $DL_URL"

    if [[ "$DL_URL" == *.tar.zst ]]; then
        curl -fL "$DL_URL" -o "$TMP_DIR/ollama.tar.zst"
        rm -rf "$HOME/ollama_local/bin" "$HOME/ollama_local/lib"
        if command -v zstd >/dev/null 2>&1; then
            tar --zstd -xf "$TMP_DIR/ollama.tar.zst" -C "$HOME/ollama_local"
        else
            python3 -c "import zstandard, tarfile; d=zstandard.ZstdDecompressor().stream_reader(open('$TMP_DIR/ollama.tar.zst','rb')); tarfile.open(fileobj=d, mode='r|').extractall('$HOME/ollama_local')"
        fi
    else
        curl -fL "$DL_URL" -o "$TMP_DIR/ollama.tgz"
        rm -rf "$HOME/ollama_local/bin" "$HOME/ollama_local/lib"
        tar -xzf "$TMP_DIR/ollama.tgz" -C "$HOME/ollama_local"
    fi

    rm -rf "$TMP_DIR"
    echo "[OK] Upgrade Ollama selesai! Versi sekarang:"
    "$OLLAMA_BIN" --version || true
else
    echo "[INFO] Ollama lokal sudah v$CURRENT_VER (>= v0.40.21) — melewati unduh ulang binary."
fi

# 2. Nyalakan server Ollama lokal di compute node (Port Dinamis)
PORT=$((11600 + (${SLURM_JOB_ID:-100} % 1000)))
export OLLAMA_HOST="http://127.0.0.1:$PORT"

echo ""
echo "=== [TAHAP 2/2] Menyalakan Ollama v$CURRENT_VER & Mengunduh $QWEN_TAG ==="
OLLAMA_HOST="127.0.0.1:$PORT" "$OLLAMA_BIN" serve >"/tmp/ollama_install_${SLURM_JOB_ID:-local}.log" 2>&1 &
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
echo "--- Daftar Model Sebelum Pull ($OLLAMA_MODELS) ---"
OLLAMA_HOST="$OLLAMA_HOST" "$OLLAMA_BIN" list || true

echo ""
echo "--- Mengunduh $QWEN_TAG ---"
OLLAMA_HOST="$OLLAMA_HOST" "$OLLAMA_BIN" pull "$QWEN_TAG"

echo ""
echo "--- Daftar Model Sesudah Pull ($OLLAMA_MODELS) ---"
OLLAMA_HOST="$OLLAMA_HOST" "$OLLAMA_BIN" list
echo ""
echo "[INFO] Total ukuran folder model:"
du -sh "$OLLAMA_MODELS"
echo "=================================================================="
echo "[SELESAI] Model $QWEN_TAG berhasil terpasang di $OLLAMA_MODELS!"
echo "=================================================================="
