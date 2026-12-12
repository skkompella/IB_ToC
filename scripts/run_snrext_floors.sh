#!/usr/bin/env bash
# 1) RESISC45 System B frzdec sweep (fills the missing A-vs-B SNR row), then
# 2) snrext20 floors for the two new-dataset headline points — the −20 dB
#    lever that rescued CIFAR/EuroSAT, applied to their winner recipes:
#      RESISC45 C=128 aux+T4+mix/RA + snr U(−20,20)  (~5.5 h)
#      RadioML  C=32  aux+T4+RFaug  + snr U(−20,20)  (~3 h)
# Done-markers results/logs/snrext_*.done.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate
LOG_DIR=results/logs; PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"
[[ -f "$PAUSE_FILE" ]] && rm -f "$PAUSE_FILE"

run_job() {
    local name="$1"; shift
    local done_marker="$LOG_DIR/snrext_${name}.done"
    [[ -f "$done_marker" ]] && { echo "[snrext] SKIP $name"; return 0; }
    [[ -f "$PAUSE_FILE" ]] && { echo "[snrext] PAUSED before $name"; exit 0; }
    echo "[snrext] $(date '+%F %T') ===== START $name ====="
    "$@" 2>&1 | tee -a "$LOG_DIR/snrext_${name}.log"
    local ec=$?
    if [[ $ec -eq 0 ]]; then touch "$done_marker";
        echo "[snrext] $(date '+%F %T') ===== DONE  $name ($(grep -oE 'Best val acc: [0-9.]+%' "$LOG_DIR/snrext_${name}.log" | tail -1)) ====="
    elif [[ $ec -eq 3 ]]; then echo "[snrext] PAUSED $name"; exit 0
    else echo "[snrext] $(date '+%F %T') ===== FAILED $name (exit $ec) ====="; exit "$ec"; fi
}

# 0. RESISC45 B frzdec sweep (missing row)
if [[ ! -f "$LOG_DIR/snrext_resiscB_sweep.done" ]]; then
    mkdir -p results/tier1/resisc45_systemB_frzdec
    python3 eval/snr_sweep.py --mode pipeline --system B --beta 0.01 --lam 1.0 \
        --dataset resisc45 --checkpoint checkpoints/joint_nohead_B_resisc45_C128_beta0.01_lam1.0_frzdec.pt \
        --latent_channels 128 --split val --no_wandb \
        --results_dir results/tier1/resisc45_systemB_frzdec 2>&1 | grep -E "SNR=" \
        | tee -a "$LOG_DIR/snrext_resiscB_sweep.log"
    touch "$LOG_DIR/snrext_resiscB_sweep.done"
    echo "[snrext] $(date '+%F %T') ===== DONE  resiscB_sweep ====="
fi

# 1. RESISC45 C=128 winner + snrext20
run_job resisc45_joint python3 train/joint_vib.py \
    --dataset resisc45 --system A --classifier_arch conv_se_gap \
    --latent_channels 128 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs 150 --batch_size 32 --no_head_warmup \
    --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 \
    --augment --random_erasing 0.25 --randaugment --mixup_alpha 0.2 \
    --swa --swa_start_frac 0.75 \
    --snr_db_min -20 \
    --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4auxconv_mixraswa_snrext20 \
    --vae_ckpt checkpoints/vae_resisc45_C128_auxconv0.5_pretrained.pt \
    --stop_file "$PAUSE_FILE" --resume
ckpt="checkpoints/joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T4auxconv_mixraswa_snrext20.pt"
if [[ -f "$ckpt" && ! -f "$LOG_DIR/snrext_resisc45_sweep.done" ]]; then
    outdir=results/tier1/resisc45_kd1.0T4auxconv_mixraswa_snrext20; mkdir -p "$outdir"
    python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
        --dataset resisc45 --checkpoint "$ckpt" --latent_channels 128 \
        --split val --no_wandb --results_dir "$outdir" 2>&1 | grep -E "SNR="
    touch "$LOG_DIR/snrext_resisc45_sweep.done"
fi

# 2. RadioML C=32 winner + snrext20
run_job radioml_joint python3 train/joint_vib.py \
    --dataset radioml --system A --classifier_arch conv_se_gap \
    --latent_channels 32 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs 150 --batch_size 128 --no_head_warmup \
    --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 \
    --augment \
    --snr_db_min -20 \
    --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4_snrext20 \
    --vae_ckpt checkpoints/vae_radioml_C32_auxconv0.5_pretrained.pt \
    --stop_file "$PAUSE_FILE" --resume
ckpt="checkpoints/joint_nohead_A_radioml_C32_beta0.01_conv_se_gap_kd1.0T4_snrext20.pt"
if [[ -f "$ckpt" && ! -f "$LOG_DIR/snrext_radioml_sweep.done" ]]; then
    outdir=results/tier1/radioml_kd1.0T4_snrext20; mkdir -p "$outdir"
    python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
        --dataset radioml --checkpoint "$ckpt" --latent_channels 32 \
        --split val --no_wandb --results_dir "$outdir" 2>&1 | grep -E "SNR="
    touch "$LOG_DIR/snrext_radioml_sweep.done"
fi
echo "[snrext] $(date '+%F %T') All complete."
