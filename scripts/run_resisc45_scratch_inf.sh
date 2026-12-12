#!/usr/bin/env bash
# RESISC45 System A end-to-end from scratch at effectively inf SNR (train snr
# fixed 100 dB, val at inf) — the scratch-vs-two-stage cell for RESISC45,
# comparable to RadioML scratchinf A (91.9 vs two-stage 94.2). Joint-only.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate
mkdir -p results/logs
echo "[r45scratch] $(date '+%F %T') START"
python3 train/joint_vib.py \
    --dataset resisc45 --system A --classifier_arch conv_se_gap --no_pretrain \
    --latent_channels 128 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs 150 --batch_size 32 --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 --augment --random_erasing 0.25 \
    --kd_lambda 0.0 --snr_db_min 100 --snr_db_max 100 --run_tag scratchinf \
    --stop_file results/PAUSE --resume 2>&1 | tee -a results/logs/resisc45_scratchinf.log
echo "[r45scratch] $(date '+%F %T') COMPLETE ($(grep -oE 'Best val acc: [0-9.]+%' results/logs/resisc45_scratchinf.log | tail -1))"
