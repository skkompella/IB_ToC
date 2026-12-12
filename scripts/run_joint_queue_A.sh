#!/usr/bin/env bash
#
# Queue Stage 3b joint VIB training for System A — warmup vs. no-warmup ablation.
#
# Runs four jobs in order (one GPU job at a time):
#   1. resblock_head  WITH head warmup   (loads classifier_A_C{C}_resblock_head_pretrained.pt)
#   2. flatten_mlp    WITH head warmup   (loads classifier_A_C{C}_flatten_mlp_pretrained.pt)
#   3. resblock_head  NO head warmup     (--no_head_warmup: VAE warm-started, head random)
#   4. flatten_mlp    NO head warmup     (--no_head_warmup)
#
# All four warm-start the pretrained VAE (vae_C{C}_pretrained.pt). The no-warmup
# pair isolates the value of Stage-3a head warmup vs. VAE pretraining alone.
#
# Usage:
#   ./run_joint_queue_A.sh                         # C=128, beta=0.01, 50 epochs (defaults)
#   BETA=0.1 EPOCHS=30 ./run_joint_queue_A.sh      # override
#   nohup ./run_joint_queue_A.sh > results/logs/joint_queue_A.log 2>&1 &   # detached
#
#   # Run only a subset / resume from a later job (comma-separated "arch:flags"):
#   JOBS="flatten_mlp:,resblock_head:--no_head_warmup" ./run_joint_queue_A.sh
#
# A failure in one run does NOT abort the queue — it logs and moves on.
#
# ---------------------------------------------------------------------------
# SKIPPING A RUN
# ---------------------------------------------------------------------------
# While a run is in progress you can skip it and advance to the next one:
#
#   * Attached to a terminal:
#       - Press  Ctrl+C  once          -> skip the CURRENT run, continue queue.
#       - Press  Ctrl+C  twice (<3s)   -> abort the WHOLE queue.
#       - Press  q  then Enter         -> skip the CURRENT run (TTY only).
#
#   * Detached (nohup / background) — Ctrl+C and 'q' are unavailable, so use
#     signals against the QUEUE SCRIPT's PID (printed at startup; also `pgrep
#     -f run_joint_queue_A.sh`):
#       - kill -USR1 <pid>             -> skip the current run, continue queue.
#       - kill -USR2 <pid>             -> abort the whole queue.

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

C="${C:-128}"
BETA="${BETA:-0.01}"
EPOCHS="${EPOCHS:-50}"
LOG_DIR=results/logs
mkdir -p "$LOG_DIR"

# Each entry: "arch:extra_flags".  Empty flags = WITH head warmup.
# Override the whole list (or resume from a later job) with JOBS=...
if [[ -n "${JOBS:-}" ]]; then
    IFS=',' read -r -a EXPERIMENTS <<< "$JOBS"
else
    EXPERIMENTS=(
        "resblock_head:"
        "flatten_mlp:"
        "resblock_head:--no_head_warmup"
        "flatten_mlp:--no_head_warmup"
    )
fi

# --- skip / abort signalling -------------------------------------------------
CURRENT_PID=""        # PID of the in-flight python job (empty between jobs)
SKIP_REQUESTED=0      # set by a skip signal/keypress
ABORT_REQUESTED=0     # set by an abort signal/double Ctrl+C
LAST_INT=0            # epoch-seconds of the previous Ctrl+C (double-press detect)

_kill_current() {
    # Terminate the in-flight python job (and its child workers) if any.
    if [[ -n "$CURRENT_PID" ]] && kill -0 "$CURRENT_PID" 2>/dev/null; then
        kill -TERM "$CURRENT_PID" 2>/dev/null
    fi
}

request_skip() {
    SKIP_REQUESTED=1
    echo ""
    echo "[joint-queue] $(date '+%F %T') >>> SKIP requested — stopping current run, advancing to next."
    _kill_current
}

request_abort() {
    ABORT_REQUESTED=1
    echo ""
    echo "[joint-queue] $(date '+%F %T') >>> ABORT requested — stopping current run and the whole queue."
    _kill_current
}

# Ctrl+C: single press = skip, two presses within 3s = abort.
on_int() {
    local now=$SECONDS
    if (( now - LAST_INT <= 3 )); then
        request_abort
    else
        LAST_INT=$now
        echo ""
        echo "[joint-queue] $(date '+%F %T') >>> Ctrl+C: skipping current run."\
" Press Ctrl+C again within 3s to abort the whole queue."
        SKIP_REQUESTED=1
        _kill_current
    fi
}

trap on_int INT          # Ctrl+C when attached
trap request_skip USR1   # kill -USR1 <pid>  (detached skip)
trap request_abort USR2  # kill -USR2 <pid>  (detached abort)

# Optional 'q'-to-skip reader — only when stdin is a real terminal. For detached
# jobs there's no TTY, so this loop is simply not started (use kill -USR1 there).
if [[ -t 0 ]]; then
    (
        while IFS= read -r key; do
            if [[ "$key" == "q" || "$key" == "Q" ]]; then
                kill -USR1 "$$" 2>/dev/null
            fi
        done
    ) &
    KEY_READER_PID=$!
else
    KEY_READER_PID=""
fi

cleanup() {
    [[ -n "$KEY_READER_PID" ]] && kill "$KEY_READER_PID" 2>/dev/null
}
trap cleanup EXIT
# ----------------------------------------------------------------------------

# Busy while any OTHER project GPU training job runs. joint_vib.py is deliberately
# excluded so this queue's own jobs don't block the next one.
gpu_busy() {
    pgrep -f "train/pretrain_vae.py"   >/dev/null 2>&1 && return 0
    pgrep -f "train/finetune_noise.py" >/dev/null 2>&1 && return 0
    pgrep -f "train/pretrain_heads.py" >/dev/null 2>&1 && return 0
    return 1
}

echo "[joint-queue] $(date '+%F %T') Queue PID $$ (skip: Ctrl+C or 'kill -USR1 $$'; abort: 2x Ctrl+C or 'kill -USR2 $$')."
echo "[joint-queue] $(date '+%F %T') Waiting for all GPU training jobs to finish..."
while gpu_busy; do
    sleep 30
done

VAE_CKPT="checkpoints/vae_C${C}_pretrained.pt"
if [[ ! -f "$VAE_CKPT" ]]; then
    echo "[joint-queue] $(date '+%F %T') ERROR: $VAE_CKPT not found. Aborting."
    exit 1
fi
echo "[joint-queue] $(date '+%F %T') GPU free. C=${C}, beta=${BETA}, ${EPOCHS} epochs each."
echo "[joint-queue] $(date '+%F %T') Queue: ${EXPERIMENTS[*]}"

for EXP in "${EXPERIMENTS[@]}"; do
    (( ABORT_REQUESTED )) && break

    ARCH="${EXP%%:*}"
    FLAGS="${EXP#*:}"
    if [[ -n "$FLAGS" ]]; then WTAG="nohead"; else WTAG="warmup"; fi
    LOG="$LOG_DIR/joint_A_C${C}_beta${BETA}_${ARCH}_${WTAG}.log"

    SKIP_REQUESTED=0   # reset per-run

    echo "[joint-queue] $(date '+%F %T') ===== START arch=${ARCH} (${WTAG}) ====="
    # Launch python in the background so the trap handlers can interrupt `wait`
    # promptly and kill the job. Output is tee'd to the per-run log.
    python3 train/joint_vib.py --system A --latent_channels "$C" --beta "$BETA" \
            --classifier_arch "$ARCH" --epochs "$EPOCHS" $FLAGS \
            > >(tee "$LOG") 2>&1 &
    CURRENT_PID=$!
    wait "$CURRENT_PID"
    STATUS=$?
    CURRENT_PID=""

    if (( SKIP_REQUESTED )); then
        echo "[joint-queue] $(date '+%F %T') ===== SKIPPED arch=${ARCH} (${WTAG}) (see $LOG) ====="
    elif (( ABORT_REQUESTED )); then
        echo "[joint-queue] $(date '+%F %T') ===== ABORTED arch=${ARCH} (${WTAG}) (see $LOG) ====="
        break
    elif (( STATUS == 0 )); then
        echo "[joint-queue] $(date '+%F %T') ===== DONE  arch=${ARCH} (${WTAG}) ====="
    else
        echo "[joint-queue] $(date '+%F %T') ===== FAILED arch=${ARCH} (${WTAG}) (status $STATUS, see $LOG) ====="
    fi
done

if (( ABORT_REQUESTED )); then
    echo "[joint-queue] $(date '+%F %T') Queue aborted by user."
else
    echo "[joint-queue] $(date '+%F %T') All joint VIB runs complete."
fi
