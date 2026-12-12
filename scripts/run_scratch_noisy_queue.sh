#!/usr/bin/env bash
# End-to-end (random init, --no_pretrain) System A with per-batch SNR
# U(-10,20) for EuroSAT and RESISC45 at C=128: the missing end-to-end cells of
# the paper's receiver-comparison table (EuroSAT had no end-to-end run; the
# RESISC45 end-to-end run was noise-free only). Same recipe as
# run_radioml_scratchA_noisy.sh (no KD). Joint + sweep, sequential.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate
mkdir -p results/logs
for cfg in "eurosat 64" "resisc45 32"; do
  set -- $cfg; ds=$1; bs=$2
  [ -f results/PAUSE ] && { echo "[scratchq] PAUSE present, stopping"; exit 0; }
  mkdir -p results/tier1/${ds}_scratchnoisy_A
  echo "[scratchq] $(date '+%F %T') START $ds"
  python3 train/joint_vib.py \
      --dataset $ds --system A --classifier_arch conv_se_gap --no_pretrain \
      --latent_channels 128 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
      --epochs 150 --batch_size $bs --weight_decay 1e-4 --label_smoothing 0.1 \
      --lr_encoder 1e-4 --lr_head 1e-3 --augment --random_erasing 0.25 \
      --kd_lambda 0.0 --run_tag scratchnoisy --stop_file results/PAUSE --resume \
      2>&1 | tee -a results/logs/${ds}_scratchA_noisy.log
  python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
      --dataset $ds --checkpoint checkpoints/nopretrain_A_${ds}_C128_beta0.01_conv_se_gap_scratchnoisy.pt \
      --latent_channels 128 --split val --no_wandb \
      --results_dir results/tier1/${ds}_scratchnoisy_A 2>&1 | grep -E "SNR="
  echo "[scratchq] $(date '+%F %T') COMPLETE $ds ($(grep -oE 'Best val acc: [0-9.]+%' results/logs/${ds}_scratchA_noisy.log | tail -1))"
done
