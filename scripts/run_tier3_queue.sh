#!/usr/bin/env bash
#
# Tier-3 queue — the unified recipe sweep (System A, conv_se_gap, betashock).
# Each job runs training THEN immediately its own val SNR sweep, so results
# are complete the moment a job finishes (no separate watcher needed).
#
# Motivation from Tier-1/2 (see RESEARCH_ACCURACY_IMPROVEMENTS.md):
#   * KD from the clean ResNet-18 teacher raised inf-SNR accuracy at EVERY C
#     (+0.22 to +0.98 pp) but cost low-SNR accuracy at C >= 64.
#   * Extended-SNR training rescues the low-SNR end.
#   * The COMBO at C=128 (kd1.0T4_snrext20) dominates the baseline at every
#     SNR point (-20: 87.5 vs 79.9; inf: 89.4 vs 89.3).
#   * At C=4 the softer floor -15 beat -20 (-10 dB: 68.6 vs 61.3; no ceiling tax),
#     so small C uses -15 and large C uses -20; C=16 is run BOTH ways to locate
#     the crossover and justify the rule in the paper.
#
#   1. G1_combo15_C16  KD + U(-15,20)   tag: kd1.0T4_snrext15   (baseline still wins here)
#   2. G1_combo20_C64  KD + U(-20,20)   tag: kd1.0T4_snrext20   (KD lost -20 dB here)
#   3. G1_combo20_C32  KD + U(-20,20)   tag: kd1.0T4_snrext20
#   4. G1_combo15_C8   KD + U(-15,20)   tag: kd1.0T4_snrext15
#   5. G1_combo15_C4   KD + U(-15,20)   tag: kd1.0T4_snrext15
#   6. G1_combo20_C16  KD + U(-20,20)   tag: kd1.0T4_snrext20   (crossover ablation)
#   7. G2_kd0.5_C128   KD lambda=0.5    tag: kd0.5T4            (tune toward JFS 90.0)
#   8. G2_kdT2_C128    KD T=2           tag: kd1.0T2
#
# Usage:
#   nohup ./scripts/run_tier3_queue.sh > results/logs/tier3_queue.log 2>&1 &
#
# Pause (graceful, at next epoch boundary):   ./scripts/pause_tier1.sh
# Resume:  re-run this script — finished jobs skip via .done markers, a
#          half-trained job continues from its saved epoch (--resume).

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[tier3] $(date '+%F %T') Removing stale $PAUSE_FILE (queue is starting)."
    rm -f "$PAUSE_FILE"
fi

BASE_FLAGS=(--system A --classifier_arch conv_se_gap
            --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10
            --epochs "$EPOCHS" --no_head_warmup
            --weight_decay 1e-4 --label_smoothing 0.1
            --lr_encoder 1e-4 --lr_head 1e-3
            --augment --random_erasing 0.25
            --stop_file "$PAUSE_FILE" --resume)

# Each entry: "job_name|C|tag|extra flags"
JOBS=(
    "G1_combo15_C16|16|kd1.0T4_snrext15|--kd_lambda 1.0 --kd_T 4.0 --snr_db_min -15"
    "G1_combo20_C64|64|kd1.0T4_snrext20|--kd_lambda 1.0 --kd_T 4.0 --snr_db_min -20"
    "G1_combo20_C32|32|kd1.0T4_snrext20|--kd_lambda 1.0 --kd_T 4.0 --snr_db_min -20"
    "G1_combo15_C8|8|kd1.0T4_snrext15|--kd_lambda 1.0 --kd_T 4.0 --snr_db_min -15"
    "G1_combo15_C4|4|kd1.0T4_snrext15|--kd_lambda 1.0 --kd_T 4.0 --snr_db_min -15"
    "G1_combo20_C16|16|kd1.0T4_snrext20|--kd_lambda 1.0 --kd_T 4.0 --snr_db_min -20"
    "G2_kd0.5_C128|128|kd0.5T4|--kd_lambda 0.5 --kd_T 4.0"
    "G2_kdT2_C128|128|kd1.0T2|--kd_lambda 1.0 --kd_T 2.0"
)

echo "[tier3] $(date '+%F %T') Queue start: ${#JOBS[@]} jobs, ${EPOCHS} epochs each."
echo "[tier3] Pause with: ./scripts/pause_tier1.sh   (takes effect at the next epoch boundary)"

for job in "${JOBS[@]}"; do
    IFS='|' read -r name C tag extra <<< "$job"
    done_marker="$LOG_DIR/tier3_${name}.done"
    log_file="$LOG_DIR/tier3_${name}.log"

    if [[ -f "$done_marker" ]]; then
        echo "[tier3] $(date '+%F %T') SKIP  $name (done marker exists)"
        continue
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[tier3] $(date '+%F %T') PAUSED before $name — queue stopped."
        exit 0
    fi

    echo "[tier3] $(date '+%F %T') ===== START $name ====="
    echo "[tier3]   C=$C tag=$tag flags: $extra"
    # shellcheck disable=SC2086
    python3 train/joint_vib.py "${BASE_FLAGS[@]}" --latent_channels "$C" \
        --run_tag "$tag" $extra 2>&1 | tee -a "$log_file"
    ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[tier3] $(date '+%F %T') ===== DONE  $name ====="
        # --- integrated sweep: results are complete when the job is ---
        ckpt="checkpoints/joint_nohead_A_C${C}_beta0.01_conv_se_gap_${tag}.pt"
        outdir="results/tier1/${tag}"
        if [[ -f "$ckpt" ]]; then
            mkdir -p "$outdir"
            echo "[tier3] $(date '+%F %T') sweeping $tag C=$C ..."
            python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
                --checkpoint "$ckpt" --latent_channels "$C" \
                --split val --no_wandb --results_dir "$outdir" \
                2>&1 | grep -E "SNR=" | tail -10
        else
            echo "[tier3] WARN: checkpoint missing, skipped sweep: $ckpt"
        fi
    elif [[ $ec -eq 3 ]]; then
        echo "[tier3] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        echo "[tier3] Queue stopped. Re-run ./scripts/run_tier3_queue.sh to continue."
        exit 0
    else
        echo "[tier3] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
    fi
done

echo "[tier3] $(date '+%F %T') All Tier-3 jobs complete."
echo "[tier3] Refresh reports:  python3 eval/aggregate_results.py && python3 eval/plot_experiment_figures.py"
