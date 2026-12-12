#!/usr/bin/env bash
# Scratch-A-noisy: the missing 2x2 attribution cell (end-to-end from random
# init, System A, per-batch SNR U(-10,20)). RF analog of the CIFAR JFS
# baseline. Joint + sweep.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate
mkdir -p results/logs results/tier1/radioml_scratchnoisy_A
echo "[scratchAn] $(date '+%F %T') START"
python3 train/joint_vib.py \
    --dataset radioml --system A --classifier_arch conv_se_gap --no_pretrain \
    --latent_channels 32 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs 150 --batch_size 128 --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 --augment --kd_lambda 0.0 \
    --run_tag scratchnoisy --stop_file results/PAUSE --resume \
    2>&1 | tee -a results/logs/radioml_scratchA_noisy.log
python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
    --dataset radioml --checkpoint checkpoints/nopretrain_A_radioml_C32_beta0.01_conv_se_gap_scratchnoisy.pt \
    --latent_channels 32 --split val --no_wandb \
    --results_dir results/tier1/radioml_scratchnoisy_A 2>&1 | grep -E "SNR="
echo "[scratchAn] $(date '+%F %T') COMPLETE ($(grep -oE 'Best val acc: [0-9.]+%' results/logs/radioml_scratchA_noisy.log | tail -1))"
