#!/usr/bin/env bash
#
# Tier-1 accuracy experiments queue (System A, conv_se_gap, betashock recipe).
# One GPU job at a time. Every job uses the exact jfsparity_betashock winning
# recipe plus ONE experimental knob (see RESEARCH_ACCURACY_IMPROVEMENTS.md):
#
#   1. E1  C=4    training SNR extended to U(-20, 20)      tag: snrext20
#   2. E1  C=8    training SNR extended to U(-20, 20)      tag: snrext20
#   3. E2  C=128  KD from clean ResNet-18 teacher          tag: kd1.0T4
#   4. E3  C=4    noise-consistency regularizer            tag: nc1.0
#   5. E4  C=4    latent-channel masking p=0.25            tag: mask0.25
#   6. E3  C=128  noise-consistency regularizer            tag: nc1.0
#
# Usage:
#   nohup ./scripts/run_tier1_queue.sh > results/logs/tier1_queue.log 2>&1 &
#   EPOCHS=150 ./scripts/run_tier1_queue.sh          # override epochs (default 150)
#
# ---------------------------------------------------------------------------
# PAUSING (e.g. in the morning):
#   ./scripts/pause_tier1.sh          (equivalently: touch results/PAUSE)
# The in-flight run saves a full resume checkpoint at the next epoch boundary
# and exits; the queue then stops launching new jobs.
#
# RESUMING (e.g. the next evening):
#   nohup ./scripts/run_tier1_queue.sh > results/logs/tier1_queue.log 2>&1 &
# The queue clears the PAUSE file, skips jobs already finished (.done markers
# in results/logs/) and every job runs with --resume, so a half-trained job
# continues from its saved epoch instead of restarting.
# ---------------------------------------------------------------------------

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

# A stale PAUSE file would stop the first run after one epoch — clear it.
if [[ -f "$PAUSE_FILE" ]]; then
    echo "[tier1] $(date '+%F %T') Removing stale $PAUSE_FILE (queue is starting)."
    rm -f "$PAUSE_FILE"
fi

BASE_FLAGS=(--system A --classifier_arch conv_se_gap
            --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10
            --epochs "$EPOCHS" --no_head_warmup
            --weight_decay 1e-4 --label_smoothing 0.1
            --lr_encoder 1e-4 --lr_head 1e-3
            --augment --random_erasing 0.25
            --stop_file "$PAUSE_FILE" --resume)

# Each entry: "job_name|extra flags". Priority order (cheapest hypothesis first).
JOBS=(
    "E1_snrext20_C4|--latent_channels 4 --snr_db_min -20 --run_tag snrext20"
    "E1_snrext20_C8|--latent_channels 8 --snr_db_min -20 --run_tag snrext20"
    "E2_kd_C128|--latent_channels 128 --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4"
    "E3_nc_C4|--latent_channels 4 --nc_lambda 1.0 --run_tag nc1.0"
    "E4_mask_C4|--latent_channels 4 --latent_mask_p 0.25 --run_tag mask0.25"
    "E3_nc_C128|--latent_channels 128 --nc_lambda 1.0 --run_tag nc1.0"
)

echo "[tier1] $(date '+%F %T') Queue start: ${#JOBS[@]} jobs, ${EPOCHS} epochs each."
echo "[tier1] Pause with: ./scripts/pause_tier1.sh   (takes effect at the next epoch boundary)"

for job in "${JOBS[@]}"; do
    name="${job%%|*}"
    extra="${job#*|}"
    done_marker="$LOG_DIR/tier1_${name}.done"
    log_file="$LOG_DIR/tier1_${name}.log"

    if [[ -f "$done_marker" ]]; then
        echo "[tier1] $(date '+%F %T') SKIP  $name (done marker exists)"
        continue
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[tier1] $(date '+%F %T') PAUSED before $name — queue stopped."
        exit 0
    fi

    echo "[tier1] $(date '+%F %T') ===== START $name ====="
    echo "[tier1]   flags: $extra"
    # tee -a: resumed jobs append to their log instead of clobbering it
    # shellcheck disable=SC2086
    python3 train/joint_vib.py "${BASE_FLAGS[@]}" $extra 2>&1 | tee -a "$log_file"
    ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[tier1] $(date '+%F %T') ===== DONE  $name ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[tier1] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        echo "[tier1] Queue stopped. Re-run ./scripts/run_tier1_queue.sh to continue."
        exit 0
    else
        echo "[tier1] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
    fi
done

echo "[tier1] $(date '+%F %T') All Tier-1 jobs complete."
