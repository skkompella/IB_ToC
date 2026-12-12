#!/usr/bin/env bash
#
# EuroSAT trial — 1/6 compression (C=128) compressor + classifier.
#
# EuroSAT is natively 64x64, so this runs the existing CIFAR-resolution
# configuration: 4x4 latent, C=128 -> 2048/12288 source dims = 1/6
# (0.5 latent dims per pixel). Tactical story: satellite imagery classified
# over a bandwidth-constrained, low-SNR link.
#
# Jobs (done-markers in results/logs/eurosat_*.done):
#   1. teacher   ResNet-18 (ImageNet-pretrained) on clean EuroSAT   (~15 min)
#                -> checkpoints/resnet18_eurosat_teacher.pt (clean ceiling, expect ~97-98%)
#   2. pretrain  Stage-1 VAE, C=128, recon+KL                      (~45 min)
#                -> checkpoints/vae_eurosat_C128_pretrained.pt
#   3. joint     Stage-3 best recipe (betashock + kd1.0T2)         (~1.5-2 h)
#                -> checkpoints/joint_nohead_A_eurosat_C128_beta0.01_conv_se_gap_kd1.0T2.pt
#   4. sweep     val SNR sweep -> results/tier1/eurosat_kd1.0T2/
#
# Optional head-depth probe (commented in-line below): re-run job 3 with
# --classifier_arch resblock_head. Off by default: at a 4x4 latent the CIFAR
# head bake-off already showed conv_se_gap wins; the depth hypothesis is
# specific to the 8x8 (ImageNette) latent.
#
# Usage:
#   nohup ./scripts/run_eurosat_trial.sh > results/logs/eurosat_trial.log 2>&1 &
# Pause: ./scripts/pause_tier1.sh (joint job pauses at epoch boundary; re-run to resume)

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-100}"
TEACHER_EPOCHS="${TEACHER_EPOCHS:-30}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[eurosat] $(date '+%F %T') Removing stale $PAUSE_FILE (trial is starting)."
    rm -f "$PAUSE_FILE"
fi

run_job() {
    local name="$1"; shift
    local done_marker="$LOG_DIR/eurosat_${name}.done"
    local log_file="$LOG_DIR/eurosat_${name}.log"
    if [[ -f "$done_marker" ]]; then
        echo "[eurosat] $(date '+%F %T') SKIP  $name (done marker exists)"
        return 0
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[eurosat] $(date '+%F %T') PAUSED before $name — trial stopped."
        exit 0
    fi
    echo "[eurosat] $(date '+%F %T') ===== START $name ====="
    echo "[eurosat]   C=128 tag=kd1.0T2 flags: $*"
    "$@" 2>&1 | tee -a "$log_file"
    local ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[eurosat] $(date '+%F %T') ===== DONE  $name ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[eurosat] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        echo "[eurosat] Re-run ./scripts/run_eurosat_trial.sh to continue."
        exit 0
    else
        echo "[eurosat] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
        exit "$ec"
    fi
}

echo "[eurosat] $(date '+%F %T') Trial start (teacher ${TEACHER_EPOCHS} ep, pretrain ${PRETRAIN_EPOCHS} ep, joint ${EPOCHS} ep)."

# 1. Clean teacher / upper bound.
run_job teacher python3 train/train_resnet_baseline.py \
    --dataset eurosat --epochs "$TEACHER_EPOCHS" --batch_size 64 \
    --augment --random_erasing 0.25 --run_tag teacher --no_wandb

# 2. Stage-1 VAE pretrain (proven recon-only recipe).
run_job pretrain python3 train/pretrain_vae.py \
    --dataset eurosat --latent_channels 128 \
    --epochs "$PRETRAIN_EPOCHS" --batch_size 128

# 3. Stage-3 joint, best CIFAR recipe (betashock + kd lambda=1 T=2).
#    Head-depth probe variant: swap --classifier_arch conv_se_gap for
#    resblock_head and --run_tag kd1.0T2 for kd1.0T2_resblock.
run_job joint python3 train/joint_vib.py \
    --dataset eurosat --system A --classifier_arch conv_se_gap \
    --latent_channels 128 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs "$EPOCHS" --batch_size 64 --no_head_warmup \
    --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 \
    --augment --random_erasing 0.25 \
    --kd_lambda 1.0 --kd_T 2.0 --run_tag kd1.0T2 \
    --stop_file "$PAUSE_FILE" --resume

# 4. Integrated val SNR sweep.
ckpt="checkpoints/joint_nohead_A_eurosat_C128_beta0.01_conv_se_gap_kd1.0T2.pt"
outdir="results/tier1/eurosat_kd1.0T2"
if [[ -f "$ckpt" && ! -f "$LOG_DIR/eurosat_sweep.done" ]]; then
    mkdir -p "$outdir"
    echo "[eurosat] $(date '+%F %T') sweeping kd1.0T2 C=128 (val) ..."
    python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
        --dataset eurosat --checkpoint "$ckpt" --latent_channels 128 \
        --split val --no_wandb --results_dir "$outdir" \
        2>&1 | tee -a "$LOG_DIR/eurosat_sweep.log" | grep -E "SNR="
    touch "$LOG_DIR/eurosat_sweep.done"
fi

echo "[eurosat] $(date '+%F %T') Trial complete."
echo "[eurosat] Result CSV: $outdir/eval_A_eurosat_C128_beta0.01_val.csv"
echo "[eurosat] Teacher ceiling: tail -1 results/resnet18_eurosat_teacher.csv"
