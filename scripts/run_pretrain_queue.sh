#!/usr/bin/env bash
#
# Queue VAE pretraining for a sequence of latent channel counts.
# Waits for the in-progress C=128 run to finish, then trains C = 64 32 16 8 4
# sequentially (one GPU job at a time). Each run's console output is tee'd to
# results/logs/pretrain_C{C}.log so you can check progress / failures later.
#
# Usage:
#   ./scripts/run_pretrain_queue.sh              # 100 epochs each (default)
#   EPOCHS=50 ./scripts/run_pretrain_queue.sh    # override epoch count
#   nohup ./scripts/run_pretrain_queue.sh > results/logs/queue.log 2>&1 &   # detached
#
# A failure in one C does NOT abort the queue — it logs and moves on.

set -o pipefail   # capture the python exit status through the tee pipe
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-100}"
CHANNELS=(64 32 16 8 4)
LOG_DIR=results/logs
mkdir -p "$LOG_DIR"

echo "[queue] $(date '+%F %T') Waiting for current C=128 pretraining to finish..."
# Match the running foreground job; exclude this script itself by matching the
# full python invocation. Poll every 30s.
while pgrep -f "pretrain_vae.py --latent_channels 128" >/dev/null 2>&1; do
    sleep 30
done
echo "[queue] $(date '+%F %T') C=128 finished. Queue: ${CHANNELS[*]} (${EPOCHS} epochs each)"

for C in "${CHANNELS[@]}"; do
    echo "[queue] $(date '+%F %T') ===== START C=${C} ====="
    if python3 train/pretrain_vae.py --latent_channels "$C" --epochs "$EPOCHS" \
            2>&1 | tee "$LOG_DIR/pretrain_C${C}.log"; then
        echo "[queue] $(date '+%F %T') ===== DONE  C=${C} ====="
    else
        echo "[queue] $(date '+%F %T') ===== FAILED C=${C} (see $LOG_DIR/pretrain_C${C}.log) ====="
    fi
done

echo "[queue] $(date '+%F %T') All pretraining runs complete."
