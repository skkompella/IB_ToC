#!/usr/bin/env bash
#
# RadioML 2018.01A trial — first non-image modality (24-class AMC on IQ frames).
#
# 1-D pipeline: VAE1d (6 stride-2 stages, [2,1024] -> [C,16] latent) so
# k = 16C symbols, identical accounting to the image pipelines; R = C/128.
# Primary operating point C=32 (R = 1/4, 512 symbols). Future rate sweep:
# C in {8, 16, 64} (R = 1/16, 1/8, 1/2).
#
# Full-stack recipe (per plan): aux-CE Stage-1 + KD lambda=1 T=4 + RF
# augmentations (phase rotation / circular shift / amp scale); mixup OFF.
#
# Jobs (done-markers in results/logs/radioml_*.done):
#   1. teacher   IQResNet from scratch on clean frames       (~15 min)
#                -> checkpoints/resnet18_radioml_teacher.pt
#                   (filename contract; the arch is models/iq_teacher.py)
#   2. pretrain  Stage-1 VAE1d + conv aux-CE head            (~2-3 h)
#                -> checkpoints/vae_radioml_C32_auxconv0.5_pretrained.pt
#   3. joint     betashock + kd1.0 T=4 + RF augment          (~2-4 h)
#                -> checkpoints/joint_nohead_A_radioml_C32_beta0.01_conv_se_gap_kd1.0T4.pt
#   4. sweep     val SNR sweep -> results/tier1/radioml_kd1.0T4/
#
# Usage:
#   nohup ./scripts/run_radioml_trial.sh > results/logs/radioml_trial.log 2>&1 &
# Pause: ./scripts/pause_tier1.sh (joint pauses at epoch boundary; re-run to resume)

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

if [[ ! -f data/radioml/X_train.npy ]]; then
    echo "[radioml] data/radioml/X_train.npy missing — run data/prepare_radioml.py first."
    exit 1
fi

EPOCHS="${EPOCHS:-150}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-100}"
TEACHER_EPOCHS="${TEACHER_EPOCHS:-30}"
PRE_BS="${PRE_BS:-128}"    # bs 256 OOMs the 6GB 4050 in the VAE1d pretrain
JOINT_BS="${JOINT_BS:-128}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[radioml] $(date '+%F %T') Removing stale $PAUSE_FILE (trial is starting)."
    rm -f "$PAUSE_FILE"
fi

run_job() {
    local name="$1"; shift
    local done_marker="$LOG_DIR/radioml_${name}.done"
    local log_file="$LOG_DIR/radioml_${name}.log"
    if [[ -f "$done_marker" ]]; then
        echo "[radioml] $(date '+%F %T') SKIP  $name (done marker exists)"
        return 0
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[radioml] $(date '+%F %T') PAUSED before $name — trial stopped."
        exit 0
    fi
    echo "[radioml] $(date '+%F %T') ===== START $name ====="
    echo "[radioml]   C=32 tag=kd1.0T4 flags: $*"
    "$@" 2>&1 | tee -a "$log_file"
    local ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[radioml] $(date '+%F %T') ===== DONE  $name ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[radioml] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        echo "[radioml] Re-run ./scripts/run_radioml_trial.sh to continue."
        exit 0
    else
        echo "[radioml] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
        exit "$ec"
    fi
}

echo "[radioml] $(date '+%F %T') Trial start (teacher ${TEACHER_EPOCHS} ep, pretrain ${PRETRAIN_EPOCHS} ep, joint ${EPOCHS} ep)."

# 1. Clean IQ teacher (from scratch — no ImageNet analogue for IQ).
run_job teacher python3 train/train_resnet_baseline.py \
    --dataset radioml --epochs "$TEACHER_EPOCHS" --batch_size 512 --lr 1e-3 \
    --from_scratch --augment --run_tag teacher --no_wandb

# Teacher quality gate: a weak teacher poisons KD.
t_acc=$(python3 - <<'EOF'
import torch
s = torch.load("checkpoints/resnet18_radioml_teacher.pt",
               map_location="cpu", weights_only=True)
print(f"{s.get('val_acc', 0.0):.4f}")
EOF
)
echo "[radioml] Teacher val_acc = $t_acc"
if python3 -c "import sys; sys.exit(0 if float('$t_acc') < 0.90 else 1)"; then
    echo "[radioml] WARNING: teacher val_acc < 90% — inspect before trusting the KD run."
fi

# 2. Stage-1 VAE1d pretrain WITH conv aux-CE head (E5 recipe, gamma=0.5).
run_job pretrain python3 train/pretrain_vae.py \
    --dataset radioml --latent_channels 32 \
    --epochs "$PRETRAIN_EPOCHS" --batch_size "$PRE_BS" \
    --aux_head conv --aux_cls_weight 0.5

# 3. Stage-3 joint: betashock + kd lambda=1 T=4 + RF augmentations.
#    --vae_ckpt is mandatory: the default resolves to the non-aux name.
run_job joint python3 train/joint_vib.py \
    --dataset radioml --system A --classifier_arch conv_se_gap \
    --latent_channels 32 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs "$EPOCHS" --batch_size "$JOINT_BS" --no_head_warmup \
    --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 \
    --augment \
    --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4 \
    --vae_ckpt checkpoints/vae_radioml_C32_auxconv0.5_pretrained.pt \
    --stop_file "$PAUSE_FILE" --resume

# 4. Integrated val SNR sweep.
ckpt="checkpoints/joint_nohead_A_radioml_C32_beta0.01_conv_se_gap_kd1.0T4.pt"
outdir="results/tier1/radioml_kd1.0T4"
if [[ -f "$ckpt" && ! -f "$LOG_DIR/radioml_sweep.done" ]]; then
    mkdir -p "$outdir"
    echo "[radioml] $(date '+%F %T') sweeping kd1.0T4 C=32 (val) ..."
    python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
        --dataset radioml --checkpoint "$ckpt" --latent_channels 32 \
        --split val --no_wandb --results_dir "$outdir" \
        2>&1 | tee -a "$LOG_DIR/radioml_sweep.log" | grep -E "SNR="
    touch "$LOG_DIR/radioml_sweep.done"
fi

echo "[radioml] $(date '+%F %T') Trial complete."
echo "[radioml] Result CSV: $outdir/eval_A_radioml_C32_beta0.01_val.csv"
echo "[radioml] Teacher ceiling: grep val_acc results/resnet18_radioml_teacher.csv | tail -1"
