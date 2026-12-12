#!/usr/bin/env bash
#
# RESISC45 System B — reconstruct-then-classify at the System A winner's
# operating point (C=128, R=1/6). decode(z_noisy) -> image -> ResNet-18.
#
# Choices (vs the §16 System A winner, for the A-vs-B comparison):
#   - VAE warm start: PLAIN §14 pretrain (vae_resisc45_C128_pretrained.pt,
#     PSNR 26.2 dB) — System B lives on reconstruction quality; the aux-CE
#     checkpoint traded PSNR down to 21.3 dB.
#   - Classifier: ImageNet-pretrained ResNet-18 (the 95.06% teacher evidence
#     says pretraining helps at 128px; CIFAR's randclf finding was 64px).
#   - kd1.0T4 + RandAugment + random-erasing kept for recipe parity;
#     mixup is System-A-only in joint_vib, SWA omitted (didn't help §16).
#
# Jobs (done-markers in results/logs/resisc45B_*.done):
#   1. joint  --system B, lam=1.0, betashock + kd1.0T4     (~6-7 h @ bs32)
#             -> checkpoints/joint_nohead_B_resisc45_C128_beta0.01_lam1.0_kd1.0T4.pt
#   2. sweep  val SNR sweep -> results/tier1/resisc45_systemB_kd1.0T4/
#
# Usage:
#   nohup ./run_resisc45_systemB.sh > results/logs/resisc45_systemB.log 2>&1 &

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
JOINT_BS="${JOINT_BS:-32}"
RUN_TAG="${RUN_TAG:-kd1.0T4}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ ! -f checkpoints/vae_resisc45_C128_pretrained.pt ]]; then
    echo "[resisc45B] plain pretrain checkpoint missing — run scripts/run_resisc45_trial.sh first."
    exit 1
fi
if [[ -f "$PAUSE_FILE" ]]; then
    echo "[resisc45B] $(date '+%F %T') Removing stale $PAUSE_FILE (run is starting)."
    rm -f "$PAUSE_FILE"
fi

run_job() {
    local name="$1"; shift
    local done_marker="$LOG_DIR/resisc45B_${name}.done"
    local log_file="$LOG_DIR/resisc45B_${name}.log"
    if [[ -f "$done_marker" ]]; then
        echo "[resisc45B] $(date '+%F %T') SKIP  $name (done marker exists)"
        return 0
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[resisc45B] $(date '+%F %T') PAUSED before $name — run stopped."
        exit 0
    fi
    echo "[resisc45B] $(date '+%F %T') ===== START $name ====="
    "$@" 2>&1 | tee -a "$log_file"
    local ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[resisc45B] $(date '+%F %T') ===== DONE  $name ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[resisc45B] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        exit 0
    else
        echo "[resisc45B] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
        exit "$ec"
    fi
}

echo "[resisc45B] $(date '+%F %T') System B run start (joint ${EPOCHS} ep, tag ${RUN_TAG})."

run_job joint python3 train/joint_vib.py \
    --dataset resisc45 --system B --lam 1.0 \
    --latent_channels 128 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs "$EPOCHS" --batch_size "$JOINT_BS" --no_head_warmup \
    --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 \
    --augment --random_erasing 0.25 --randaugment \
    --kd_lambda 1.0 --kd_T 4.0 --run_tag "$RUN_TAG" \
    --vae_ckpt checkpoints/vae_resisc45_C128_pretrained.pt \
    --stop_file "$PAUSE_FILE" --resume

ckpt="checkpoints/joint_nohead_B_resisc45_C128_beta0.01_lam1.0_${RUN_TAG}.pt"
outdir="results/tier1/resisc45_systemB_${RUN_TAG}"
if [[ -f "$ckpt" && ! -f "$LOG_DIR/resisc45B_sweep.done" ]]; then
    mkdir -p "$outdir"
    echo "[resisc45B] $(date '+%F %T') sweeping System B C=128 (val) ..."
    python3 eval/snr_sweep.py --mode pipeline --system B --beta 0.01 --lam 1.0 \
        --dataset resisc45 --checkpoint "$ckpt" --latent_channels 128 \
        --split val --no_wandb --results_dir "$outdir" \
        2>&1 | tee -a "$LOG_DIR/resisc45B_sweep.log" | grep -E "SNR="
    touch "$LOG_DIR/resisc45B_sweep.done"
fi

echo "[resisc45B] $(date '+%F %T') System B run complete."
echo "[resisc45B] Result CSV: $outdir/eval_B_resisc45_C128_beta0.01_lam1.0_val.csv"
