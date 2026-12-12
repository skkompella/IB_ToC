#!/usr/bin/env bash
#
# RESISC45 regularization stack: mixup(0.2) + RandAugment + SWA on top of the
# aux-CE + KD T=4 winner. Targets the ~7 pp train-val generalization gap
# (train 97.5 vs val 90.8 in the kd1.0T4auxconv run).
#
# Joint-only: reuses checkpoints/vae_resisc45_C128_auxconv0.5_pretrained.pt.
# Baseline to beat: kd1.0T4auxconv val 90.8% @ inf (teacher ceiling 95.06%).
#
# Jobs (done-markers in results/logs/resisc45mix_*.done):
#   1. joint  betashock + kd1.0 T=4 + mixup + RandAugment + SWA     (~5 h)
#             -> checkpoints/joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T4auxconv_mixraswa.pt
#   2. sweep  val SNR sweep -> results/tier1/resisc45_kd1.0T4auxconv_mixraswa/
#
# Usage:
#   nohup ./scripts/run_resisc45_mixraswa.sh > results/logs/resisc45_mixraswa.log 2>&1 &
# Pause: ./scripts/pause_tier1.sh (joint pauses at epoch boundary; re-run to resume)

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
JOINT_BS="${JOINT_BS:-32}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[resisc45mix] $(date '+%F %T') Removing stale $PAUSE_FILE (run is starting)."
    rm -f "$PAUSE_FILE"
fi

run_job() {
    local name="$1"; shift
    local done_marker="$LOG_DIR/resisc45mix_${name}.done"
    local log_file="$LOG_DIR/resisc45mix_${name}.log"
    if [[ -f "$done_marker" ]]; then
        echo "[resisc45mix] $(date '+%F %T') SKIP  $name (done marker exists)"
        return 0
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[resisc45mix] $(date '+%F %T') PAUSED before $name — run stopped."
        exit 0
    fi
    echo "[resisc45mix] $(date '+%F %T') ===== START $name ====="
    echo "[resisc45mix]   C=128 tag=kd1.0T4auxconv_mixraswa flags: $*"
    "$@" 2>&1 | tee -a "$log_file"
    local ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[resisc45mix] $(date '+%F %T') ===== DONE  $name ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[resisc45mix] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        echo "[resisc45mix] Re-run ./scripts/run_resisc45_mixraswa.sh to continue."
        exit 0
    else
        echo "[resisc45mix] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
        exit "$ec"
    fi
}

echo "[resisc45mix] $(date '+%F %T') Run start (joint ${EPOCHS} ep: mixup 0.2 + RandAugment + SWA, kd_T=4, aux ckpt)."

# 1. Joint: aux-CE warm start + T=4 KD + the regularization stack.
run_job joint python3 train/joint_vib.py \
    --dataset resisc45 --system A --classifier_arch conv_se_gap \
    --latent_channels 128 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs "$EPOCHS" --batch_size "$JOINT_BS" --no_head_warmup \
    --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 \
    --augment --random_erasing 0.25 --randaugment --mixup_alpha 0.2 \
    --swa --swa_start_frac 0.75 \
    --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4auxconv_mixraswa \
    --vae_ckpt checkpoints/vae_resisc45_C128_auxconv0.5_pretrained.pt \
    --stop_file "$PAUSE_FILE" --resume

# 2. Integrated val SNR sweep.
ckpt="checkpoints/joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T4auxconv_mixraswa.pt"
outdir="results/tier1/resisc45_kd1.0T4auxconv_mixraswa"
if [[ -f "$ckpt" && ! -f "$LOG_DIR/resisc45mix_sweep.done" ]]; then
    mkdir -p "$outdir"
    echo "[resisc45mix] $(date '+%F %T') sweeping kd1.0T4auxconv_mixraswa C=128 (val) ..."
    python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
        --dataset resisc45 --checkpoint "$ckpt" --latent_channels 128 \
        --split val --no_wandb --results_dir "$outdir" \
        2>&1 | tee -a "$LOG_DIR/resisc45mix_sweep.log" | grep -E "SNR="
    touch "$LOG_DIR/resisc45mix_sweep.done"
fi

echo "[resisc45mix] $(date '+%F %T') Run complete."
echo "[resisc45mix] Result CSV: $outdir/eval_A_resisc45_C128_beta0.01_val.csv"
echo "[resisc45mix] Baseline:   results/tier1/resisc45_kd1.0T4auxconv/eval_A_resisc45_C128_beta0.01_val.csv (inf 90.8)"
