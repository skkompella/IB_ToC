#!/usr/bin/env bash
#
# Queue Stage 3a (System A classifier head warm-start) for each ClassifierA
# architecture. Waits for the C=128 VAE pretraining to finish (the head warmup
# needs checkpoints/vae_C{C}_pretrained.pt), then trains the four heads
# sequentially (one GPU job at a time). Each run's console output is tee'd to
# results/logs/head_A_C{C}_{arch}.log so you can check progress / failures later.
#
# Usage:
#   ./run_head_queue_A.sh                       # C=128, 20 epochs each (defaults)
#   C=64 ./run_head_queue_A.sh                  # different latent size
#   EPOCHS=30 ./run_head_queue_A.sh             # override epoch count
#   nohup ./run_head_queue_A.sh > results/logs/head_queue_A.log 2>&1 &   # detached
#
# A failure in one arch does NOT abort the queue — it logs and moves on.

set -o pipefail   # capture the python exit status through the tee pipe
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

C="${C:-128}"
EPOCHS="${EPOCHS:-20}"
ARCHS=(flatten_mlp conv_se_gap cbam_conv resblock_head)
LOG_DIR=results/logs
VAE_CKPT="checkpoints/vae_C${C}_pretrained.pt"
mkdir -p "$LOG_DIR"

# Return 0 while ANY project GPU training job is still running. The head warmups
# should not compete for GPU memory with an in-progress training sweep, so we
# wait for the GPU to be free before starting. These three scripts are the only
# GPU users in this project; pretrain_heads.py is deliberately NOT listed so this
# queue's own jobs don't block it.
gpu_busy() {
    pgrep -f "train/pretrain_vae.py"   >/dev/null 2>&1 && return 0
    pgrep -f "train/finetune_noise.py" >/dev/null 2>&1 && return 0
    pgrep -f "train/joint_vib.py"      >/dev/null 2>&1 && return 0
    return 1
}

echo "[head-queue] $(date '+%F %T') Waiting for all GPU training jobs to finish..."
# Poll every 30s. This picks up the FINAL (best-PSNR) checkpoints rather than
# mid-run snapshots, and avoids GPU OOM from concurrent jobs.
while gpu_busy; do
    sleep 30
done

if [[ ! -f "$VAE_CKPT" ]]; then
    echo "[head-queue] $(date '+%F %T') ERROR: $VAE_CKPT not found. "\
"Run train/pretrain_vae.py --latent_channels ${C} first. Aborting."
    exit 1
fi
echo "[head-queue] $(date '+%F %T') Found $VAE_CKPT. "\
"Queue: ${ARCHS[*]} (C=${C}, ${EPOCHS} epochs each)"

for ARCH in "${ARCHS[@]}"; do
    echo "[head-queue] $(date '+%F %T') ===== START arch=${ARCH} ====="
    if python3 train/pretrain_heads.py --system A --latent_channels "$C" \
            --classifier_arch "$ARCH" --epochs "$EPOCHS" \
            2>&1 | tee "$LOG_DIR/head_A_C${C}_${ARCH}.log"; then
        echo "[head-queue] $(date '+%F %T') ===== DONE  arch=${ARCH} ====="
    else
        echo "[head-queue] $(date '+%F %T') ===== FAILED arch=${ARCH} "\
"(see $LOG_DIR/head_A_C${C}_${ARCH}.log) ====="
    fi
done

echo "[head-queue] $(date '+%F %T') All System A head warmups complete."
