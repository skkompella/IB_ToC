#!/usr/bin/env bash
# RadioML end-to-end FROM SCRATCH at effectively infinite SNR (train snr fixed
# at 100 dB; val at inf): System A and System B. Isolates the A-vs-B gap from
# noise robustness — does reconstruct-then-classify lag even on a perfect
# channel? No pretraining, no KD, joint-only, no sweeps.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate
mkdir -p results/logs
COMMON="--dataset radioml --latent_channels 32 --no_pretrain \
--beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
--epochs 150 --batch_size 128 --weight_decay 1e-4 --label_smoothing 0.1 \
--lr_encoder 1e-4 --lr_head 1e-3 --augment --kd_lambda 0.0 \
--snr_db_min 100 --snr_db_max 100 --run_tag scratchinf \
--stop_file results/PAUSE --resume"
for SYS in A B; do
    log="results/logs/radioml_scratchinf_${SYS}.log"
    if [[ "$SYS" == "A" ]]; then extra="--system A --classifier_arch conv_se_gap"; else extra="--system B --lam 1.0"; fi
    echo "[scratchinf] $(date '+%F %T') START system $SYS"
    python3 train/joint_vib.py $COMMON $extra 2>&1 | tee -a "$log"
    echo "[scratchinf] $(date '+%F %T') DONE system $SYS ($(grep -oE 'Best val acc: [0-9.]+%' "$log" | tail -1))"
done
echo "[scratchinf] $(date '+%F %T') Both complete."
