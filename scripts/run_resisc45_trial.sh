#!/usr/bin/env bash
#
# RESISC45 128x128 trial — 45-class aerial scene benchmark, C=128 operating point.
#
# Same compression parity as ImageNette: fully-conv VAE (16x downsample), so
# C=128 on 128x128 gives an 8x8 latent = 8192 symbols (latent dims / source
# dims = 1/6; 0.5 latent dims per pixel).
#
# Jobs (done-markers in results/logs/resisc45_*.done):
#   1. teacher   ResNet-18 (ImageNet-pretrained) on clean 128px RESISC45
#                -> checkpoints/resnet18_resisc45_teacher.pt (clean ceiling)
#   2. pretrain  Stage-1 VAE, C=128, recon+KL                 (~6-8 h @ bs32)
#                -> checkpoints/vae_resisc45_C128_pretrained.pt
#   3. joint     Stage-3 best recipe (betashock + kd1.0T2)    (~4-5 h)
#                -> checkpoints/joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T2.pt
#   4. sweep     val SNR sweep -> results/tier1/resisc45_kd1.0T2/
#
# 18,900 train images (2x ImageNette) at 128px: expect roughly 2x the
# ImageNette stage times on the RTX 4050. If OOM: halve via env (PRE_BS / JOINT_BS).
#
# Usage:
#   nohup ./scripts/run_resisc45_trial.sh > results/logs/resisc45_trial.log 2>&1 &
# Pause: ./scripts/pause_tier1.sh (joint job pauses at epoch boundary; re-run to resume)

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-100}"
TEACHER_EPOCHS="${TEACHER_EPOCHS:-30}"
PRE_BS="${PRE_BS:-32}"
JOINT_BS="${JOINT_BS:-32}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[resisc45] $(date '+%F %T') Removing stale $PAUSE_FILE (trial is starting)."
    rm -f "$PAUSE_FILE"
fi

run_job() {
    local name="$1"; shift
    local done_marker="$LOG_DIR/resisc45_${name}.done"
    local log_file="$LOG_DIR/resisc45_${name}.log"
    if [[ -f "$done_marker" ]]; then
        echo "[resisc45] $(date '+%F %T') SKIP  $name (done marker exists)"
        return 0
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[resisc45] $(date '+%F %T') PAUSED before $name — trial stopped."
        exit 0
    fi
    echo "[resisc45] $(date '+%F %T') ===== START $name ====="
    echo "[resisc45]   C=128 tag=kd1.0T2 flags: $*"
    "$@" 2>&1 | tee -a "$log_file"
    local ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[resisc45] $(date '+%F %T') ===== DONE  $name ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[resisc45] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        echo "[resisc45] Re-run ./scripts/run_resisc45_trial.sh to continue."
        exit 0
    else
        echo "[resisc45] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
        exit "$ec"
    fi
}

echo "[resisc45] $(date '+%F %T') Trial start (teacher ${TEACHER_EPOCHS} ep, pretrain ${PRETRAIN_EPOCHS} ep, joint ${EPOCHS} ep)."

# 1. Clean teacher / upper bound (ImageNet-pretrained ResNet-18, 45-way FC).
run_job teacher python3 train/train_resnet_baseline.py \
    --dataset resisc45 --epochs "$TEACHER_EPOCHS" --batch_size 32 \
    --augment --random_erasing 0.25 --run_tag teacher --no_wandb

# 2. Stage-1 VAE pretrain (proven recon-only recipe).
run_job pretrain python3 train/pretrain_vae.py \
    --dataset resisc45 --latent_channels 128 \
    --epochs "$PRETRAIN_EPOCHS" --batch_size "$PRE_BS"

# 3. Stage-3 joint, best recipe (betashock + kd lambda=1 T=2).
run_job joint python3 train/joint_vib.py \
    --dataset resisc45 --system A --classifier_arch conv_se_gap \
    --latent_channels 128 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs "$EPOCHS" --batch_size "$JOINT_BS" --no_head_warmup \
    --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 \
    --augment --random_erasing 0.25 \
    --kd_lambda 1.0 --kd_T 2.0 --run_tag kd1.0T2 \
    --stop_file "$PAUSE_FILE" --resume

# 4. Integrated val SNR sweep.
ckpt="checkpoints/joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T2.pt"
outdir="results/tier1/resisc45_kd1.0T2"
if [[ -f "$ckpt" && ! -f "$LOG_DIR/resisc45_sweep.done" ]]; then
    mkdir -p "$outdir"
    echo "[resisc45] $(date '+%F %T') sweeping kd1.0T2 C=128 (val) ..."
    python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
        --dataset resisc45 --checkpoint "$ckpt" --latent_channels 128 \
        --split val --no_wandb --results_dir "$outdir" \
        2>&1 | tee -a "$LOG_DIR/resisc45_sweep.log" | grep -E "SNR="
    touch "$LOG_DIR/resisc45_sweep.done"
fi

echo "[resisc45] $(date '+%F %T') Trial complete."
echo "[resisc45] Result CSV: $outdir/eval_A_resisc45_C128_beta0.01_val.csv"
echo "[resisc45] Teacher ceiling: grep val_acc results/resnet18_resisc45_teacher.csv | tail -1"
