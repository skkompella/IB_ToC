#!/usr/bin/env bash
#
# RESISC45 improvement run: aux-CE Stage-1 pretrain (E5, conv head gamma=0.5)
# + joint with KD T=4. Targets the fine-grained confusion failure mode found
# in the per-class analysis (palace/church, basketball/tennis, railway pairs):
# task-aware pretraining keeps discriminative detail the MSE objective
# discards; T=4 carries more inter-class similarity structure for 45 classes.
#
# Baseline to beat: kd1.0T2 val 90.0% @ inf (teacher ceiling 95.06%).
#
# Jobs (done-markers in results/logs/resisc45aux_*.done):
#   1. pretrain_aux  Stage-1 VAE + conv aux-CE head (E5 recipe)   (~8 h)
#                    -> checkpoints/vae_resisc45_C128_auxconv0.5_pretrained.pt
#   2. joint         betashock + kd1.0 T=4, warm start from aux ckpt (~4.5 h)
#                    -> checkpoints/joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T4auxconv.pt
#   3. sweep         val SNR sweep -> results/tier1/resisc45_kd1.0T4auxconv/
#
# Usage:
#   nohup ./run_resisc45_auxT4.sh > results/logs/resisc45_auxT4.log 2>&1 &
# Pause: ./scripts/pause_tier1.sh (joint pauses at epoch boundary; re-run to resume)

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-100}"
PRE_BS="${PRE_BS:-32}"
JOINT_BS="${JOINT_BS:-32}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[resisc45aux] $(date '+%F %T') Removing stale $PAUSE_FILE (run is starting)."
    rm -f "$PAUSE_FILE"
fi

run_job() {
    local name="$1"; shift
    local done_marker="$LOG_DIR/resisc45aux_${name}.done"
    local log_file="$LOG_DIR/resisc45aux_${name}.log"
    if [[ -f "$done_marker" ]]; then
        echo "[resisc45aux] $(date '+%F %T') SKIP  $name (done marker exists)"
        return 0
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[resisc45aux] $(date '+%F %T') PAUSED before $name — run stopped."
        exit 0
    fi
    echo "[resisc45aux] $(date '+%F %T') ===== START $name ====="
    echo "[resisc45aux]   C=128 tag=kd1.0T4auxconv flags: $*"
    "$@" 2>&1 | tee -a "$log_file"
    local ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[resisc45aux] $(date '+%F %T') ===== DONE  $name ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[resisc45aux] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        echo "[resisc45aux] Re-run ./run_resisc45_auxT4.sh to continue."
        exit 0
    else
        echo "[resisc45aux] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
        exit "$ec"
    fi
}

echo "[resisc45aux] $(date '+%F %T') Run start (pretrain_aux ${PRETRAIN_EPOCHS} ep, joint ${EPOCHS} ep, kd_T=4)."

# 1. Stage-1 VAE pretrain WITH conv aux-CE head (E5 recipe, gamma=0.5).
run_job pretrain_aux python3 train/pretrain_vae.py \
    --dataset resisc45 --latent_channels 128 \
    --epochs "$PRETRAIN_EPOCHS" --batch_size "$PRE_BS" \
    --aux_head conv --aux_cls_weight 0.5

# 2. Stage-3 joint: betashock + kd lambda=1 T=4, warm start from the aux ckpt.
run_job joint python3 train/joint_vib.py \
    --dataset resisc45 --system A --classifier_arch conv_se_gap \
    --latent_channels 128 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs "$EPOCHS" --batch_size "$JOINT_BS" --no_head_warmup \
    --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 \
    --augment --random_erasing 0.25 \
    --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4auxconv \
    --vae_ckpt checkpoints/vae_resisc45_C128_auxconv0.5_pretrained.pt \
    --stop_file "$PAUSE_FILE" --resume

# 3. Integrated val SNR sweep.
ckpt="checkpoints/joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T4auxconv.pt"
outdir="results/tier1/resisc45_kd1.0T4auxconv"
if [[ -f "$ckpt" && ! -f "$LOG_DIR/resisc45aux_sweep.done" ]]; then
    mkdir -p "$outdir"
    echo "[resisc45aux] $(date '+%F %T') sweeping kd1.0T4auxconv C=128 (val) ..."
    python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
        --dataset resisc45 --checkpoint "$ckpt" --latent_channels 128 \
        --split val --no_wandb --results_dir "$outdir" \
        2>&1 | tee -a "$LOG_DIR/resisc45aux_sweep.log" | grep -E "SNR="
    touch "$LOG_DIR/resisc45aux_sweep.done"
fi

echo "[resisc45aux] $(date '+%F %T') Run complete."
echo "[resisc45aux] Result CSV: $outdir/eval_A_resisc45_C128_beta0.01_val.csv"
echo "[resisc45aux] Baseline:   results/tier1/resisc45_kd1.0T2/eval_A_resisc45_C128_beta0.01_val.csv (inf 89.96)"
