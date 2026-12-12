#!/usr/bin/env bash
#
# RESISC45 rate sweep — adds operating points around the §16 C=128 winner
# (92.4% inf, tag kd1.0T4auxconv_mixraswa). At 128px the latent is 8x8, so
# k = 64C symbols and R = k/n = C/768 (same formula as EuroSAT):
#   C=8 -> R=1/96, C=32 -> R=1/24  (default C_LIST="8 32";
#   extend later with C_LIST="4 16 64" — done-markers skip finished points).
#
# Per C: aux-CE Stage-1 pretrain (~8 h) + joint winner recipe (~5 h) + val
# SNR sweep. Teacher (resnet18_resisc45_teacher.pt, 95.06%) is shared.
# ~13 h per point on the 4050.
#
# Usage:
#   nohup ./scripts/run_resisc45_rate_sweep.sh > results/logs/resisc45_rate_sweep.log 2>&1 &
# Pause: ./scripts/pause_tier1.sh (joint pauses at epoch boundary; re-run to resume)

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

if [[ ! -f checkpoints/resnet18_resisc45_teacher.pt ]]; then
    echo "[resisc45rs] shared teacher checkpoint missing — run scripts/run_resisc45_trial.sh first."
    exit 1
fi

C_LIST="${C_LIST:-8 32}"
EPOCHS="${EPOCHS:-150}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-100}"
PRE_BS="${PRE_BS:-32}"
JOINT_BS="${JOINT_BS:-32}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[resisc45rs] $(date '+%F %T') Removing stale $PAUSE_FILE (sweep is starting)."
    rm -f "$PAUSE_FILE"
fi

run_job() {
    local name="$1"; shift
    local done_marker="$LOG_DIR/resisc45_${name}.done"
    local log_file="$LOG_DIR/resisc45_${name}.log"
    if [[ -f "$done_marker" ]]; then
        echo "[resisc45rs] $(date '+%F %T') SKIP  $name (done marker exists)"
        return 0
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[resisc45rs] $(date '+%F %T') PAUSED before $name — sweep stopped."
        exit 0
    fi
    echo "[resisc45rs] $(date '+%F %T') ===== START $name ====="
    "$@" 2>&1 | tee -a "$log_file"
    local ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[resisc45rs] $(date '+%F %T') ===== DONE  $name ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[resisc45rs] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        echo "[resisc45rs] Re-run ./scripts/run_resisc45_rate_sweep.sh to continue."
        exit 0
    else
        echo "[resisc45rs] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
        exit "$ec"
    fi
}

echo "[resisc45rs] $(date '+%F %T') Rate sweep start: C in {$C_LIST} (pretrain ${PRETRAIN_EPOCHS} ep, joint ${EPOCHS} ep each)."

for C in $C_LIST; do
    run_job "C${C}_pretrain" python3 train/pretrain_vae.py \
        --dataset resisc45 --latent_channels "$C" \
        --epochs "$PRETRAIN_EPOCHS" --batch_size "$PRE_BS" \
        --aux_head conv --aux_cls_weight 0.5

    run_job "C${C}_joint" python3 train/joint_vib.py \
        --dataset resisc45 --system A --classifier_arch conv_se_gap \
        --latent_channels "$C" --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
        --epochs "$EPOCHS" --batch_size "$JOINT_BS" --no_head_warmup \
        --weight_decay 1e-4 --label_smoothing 0.1 \
        --lr_encoder 1e-4 --lr_head 1e-3 \
        --augment --random_erasing 0.25 --randaugment --mixup_alpha 0.2 \
        --swa --swa_start_frac 0.75 \
        --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4auxconv_mixraswa \
        --vae_ckpt "checkpoints/vae_resisc45_C${C}_auxconv0.5_pretrained.pt" \
        --stop_file "$PAUSE_FILE" --resume

    ckpt="checkpoints/joint_nohead_A_resisc45_C${C}_beta0.01_conv_se_gap_kd1.0T4auxconv_mixraswa.pt"
    outdir="results/tier1/resisc45_kd1.0T4auxconv_mixraswa"
    if [[ -f "$ckpt" && ! -f "$LOG_DIR/resisc45_C${C}_sweep.done" ]]; then
        mkdir -p "$outdir"
        echo "[resisc45rs] $(date '+%F %T') sweeping C=${C} (val) ..."
        python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
            --dataset resisc45 --checkpoint "$ckpt" --latent_channels "$C" \
            --split val --no_wandb --results_dir "$outdir" \
            2>&1 | tee -a "$LOG_DIR/resisc45_C${C}_sweep.log" | grep -E "SNR="
        touch "$LOG_DIR/resisc45_C${C}_sweep.done"
    fi
done

echo "[resisc45rs] $(date '+%F %T') Rate sweep complete."
echo "[resisc45rs] CSVs: results/tier1/resisc45_kd1.0T4auxconv_mixraswa/eval_A_resisc45_C{8,32,128}_beta0.01_val.csv"
