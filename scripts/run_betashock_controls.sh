#!/usr/bin/env bash
# beta-shock controls: champion recipes with the schedule OFF (constant
# beta=0.01 from epoch 1; no --beta_warmup / --beta_warmup_epochs). Replaces
# the CIFAR-10-only ablation (68.5% without / 89.2% with) with an image and an
# RF control. Joint + sweep, sequential. Waits for run_scratch_noisy_queue.sh.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate
mkdir -p results/logs
# (wait loop removed: scratch queue completed 2026-10-28 03:53)
run_one() {  # ds C bs kdT tag extra...
  local ds=$1 C=$2 bs=$3 kdT=$4 tag=$5; shift 5
  [ -f results/PAUSE ] && { echo "[noshock] PAUSE present, stopping"; exit 0; }
  mkdir -p results/tier1/${ds}_${tag}
  echo "[noshock] $(date '+%F %T') START $ds"
  python3 train/joint_vib.py \
      --dataset $ds --system A --classifier_arch conv_se_gap \
      --latent_channels $C --beta 0.01 \
      --epochs 150 --batch_size $bs --no_head_warmup \
      --weight_decay 1e-4 --label_smoothing 0.1 \
      --lr_encoder 1e-4 --lr_head 1e-3 --augment \
      --kd_lambda 1.0 --kd_T $kdT --run_tag $tag "$@" \
      --stop_file results/PAUSE --resume \
      2>&1 | tee -a results/logs/${ds}_${tag}.log
  python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
      --dataset $ds --checkpoint checkpoints/joint_nohead_A_${ds}_C${C}_beta0.01_conv_se_gap_${tag}.pt \
      --latent_channels $C --split val --no_wandb \
      --results_dir results/tier1/${ds}_${tag} 2>&1 | grep -E "SNR="
  echo "[noshock] $(date '+%F %T') COMPLETE $ds ($(grep -oE 'Best val acc: [0-9.]+%' results/logs/${ds}_${tag}.log | tail -1))"
}
run_one eurosat 128 64 2.0 kd1.0T2_noshock --random_erasing 0.25
run_one radioml 32 128 4.0 kd1.0T4_noshock --vae_ckpt checkpoints/vae_radioml_C32_auxconv0.5_pretrained.pt
