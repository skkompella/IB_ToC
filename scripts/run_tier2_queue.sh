#!/usr/bin/env bash
#
# Tier-2 follow-up experiments queue (after the Tier-1 results — see
# RESEARCH_ACCURACY_IMPROVEMENTS.md "Tier-1 experimental results").
# One GPU job at a time, betashock recipe throughout:
#
#   1. F1  C=128  KD + extended SNR U(-20,20) combined    tag: kd1.0T4_snrext20
#   2. F2  C=8    KD                                      tag: kd1.0T4
#   3. F2  C=4    KD                                      tag: kd1.0T4
#   4. F3  C=4    softer extended SNR U(-15,20)           tag: snrext15
#   5. F2  C=16   KD                                      tag: kd1.0T4
#   6. F2  C=32   KD                                      tag: kd1.0T4
#   7. F2  C=64   KD                                      tag: kd1.0T4
#
# Rationale: F1 tests whether extended-SNR training patches KD's one weakness
# (-20 dB) while keeping its ceiling gain; F2 extends the confirmed KD win to
# the full rate sweep (C=128 already done in Tier-1); F3 tries to keep some of
# the C=4 low-SNR gain without the -10 dB regression seen with U(-20,20).
#
# Usage:
#   nohup ./scripts/run_tier2_queue.sh > results/logs/tier2_queue.log 2>&1 &
#
# Pause (graceful, at next epoch boundary):   ./scripts/pause_tier1.sh
# Resume:  re-run this script — finished jobs are skipped via .done markers,
#          a half-trained job continues from its saved epoch (--resume).

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[tier2] $(date '+%F %T') Removing stale $PAUSE_FILE (queue is starting)."
    rm -f "$PAUSE_FILE"
fi

BASE_FLAGS=(--system A --classifier_arch conv_se_gap
            --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10
            --epochs "$EPOCHS" --no_head_warmup
            --weight_decay 1e-4 --label_smoothing 0.1
            --lr_encoder 1e-4 --lr_head 1e-3
            --augment --random_erasing 0.25
            --stop_file "$PAUSE_FILE" --resume)

JOBS=(
    "F1_kdsnrext_C128|--latent_channels 128 --kd_lambda 1.0 --kd_T 4.0 --snr_db_min -20 --run_tag kd1.0T4_snrext20"
    "F2_kd_C8|--latent_channels 8 --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4"
    "F2_kd_C4|--latent_channels 4 --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4"
    "F3_snrext15_C4|--latent_channels 4 --snr_db_min -15 --run_tag snrext15"
    "F2_kd_C16|--latent_channels 16 --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4"
    "F2_kd_C32|--latent_channels 32 --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4"
    "F2_kd_C64|--latent_channels 64 --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4"
)

echo "[tier2] $(date '+%F %T') Queue start: ${#JOBS[@]} jobs, ${EPOCHS} epochs each."
echo "[tier2] Pause with: ./scripts/pause_tier1.sh   (takes effect at the next epoch boundary)"

for job in "${JOBS[@]}"; do
    name="${job%%|*}"
    extra="${job#*|}"
    done_marker="$LOG_DIR/tier2_${name}.done"
    log_file="$LOG_DIR/tier2_${name}.log"

    if [[ -f "$done_marker" ]]; then
        echo "[tier2] $(date '+%F %T') SKIP  $name (done marker exists)"
        continue
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[tier2] $(date '+%F %T') PAUSED before $name — queue stopped."
        exit 0
    fi

    echo "[tier2] $(date '+%F %T') ===== START $name ====="
    echo "[tier2]   flags: $extra"
    # shellcheck disable=SC2086
    python3 train/joint_vib.py "${BASE_FLAGS[@]}" $extra 2>&1 | tee -a "$log_file"
    ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[tier2] $(date '+%F %T') ===== DONE  $name ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[tier2] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        echo "[tier2] Queue stopped. Re-run ./scripts/run_tier2_queue.sh to continue."
        exit 0
    else
        echo "[tier2] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
    fi
done

echo "[tier2] $(date '+%F %T') All Tier-2 jobs complete."
