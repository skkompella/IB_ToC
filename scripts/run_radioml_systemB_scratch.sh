#!/usr/bin/env bash
# RadioML System B trained END-TO-END FROM SCRATCH (user request 2026-09-09):
# encoder + decoder + classifier jointly, random init (--no_pretrain), no KD,
# CE + lam*MSE + beta*KL under channel noise. Completes the B triptych:
# scratch-joint vs warm-started-joint (collapsed, §20) vs frozen-decoder (88.3, §22).
# Joint-only, no sweep; probe the checkpoint before quoting (legibility policy).
set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate
mkdir -p results/logs
echo "[scratchB] $(date '+%F %T') START"
python3 train/joint_vib.py \
    --dataset radioml --system B --lam 1.0 --no_pretrain \
    --latent_channels 32 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs 150 --batch_size 128 \
    --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 \
    --augment --kd_lambda 0.0 --run_tag scratch \
    --stop_file results/PAUSE --resume 2>&1 | tee -a results/logs/radiomlB_scratch.log
echo "[scratchB] $(date '+%F %T') DONE ($(grep -oE 'Best val acc: [0-9.]+%' results/logs/radiomlB_scratch.log | tail -1))"
