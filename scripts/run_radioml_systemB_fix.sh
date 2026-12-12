#!/usr/bin/env bash
#
# RadioML System B — reconstruct-then-classify on IQ (first non-image System B).
# decode(z_noisy) -> waveform x_hat -> IQResNet classifier (from scratch).
# Warm start from the SAME aux-CE C=32 pretrain as the System A run (§17) so
# the A-vs-B comparison is apples-to-apples; kd1.0T4 KD kept for parity.
# Expected story: System A >> System B at this rate on RF (recon MSE 0.056
# at C=32 — waveform fidelity is poor even though classification holds).
#
# Jobs (done-markers in results/logs/radiomlBfix_*.done):
#   1. joint  --system B, lam=1.0, betashock + kd1.0T4 + RF aug    (~3-4 h)
#             -> checkpoints/joint_nohead_B_radioml_C32_beta0.01_lam1.0_kd1.0T4.pt
#   2. sweep  val SNR sweep -> results/tier1/radioml_systemB_kd1.0T4/
#
# Usage:
#   nohup ./run_radioml_systemB.sh > results/logs/radioml_systemB.log 2>&1 &

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
JOINT_BS="${JOINT_BS:-128}"
RUN_TAG="${RUN_TAG:-frzdec}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ ! -f checkpoints/vae_radioml_C32_auxconv0.5_pretrained.pt ]]; then
    echo "[radiomlBfix] aux pretrain checkpoint missing — run scripts/run_radioml_trial.sh first."
    exit 1
fi
if [[ -f "$PAUSE_FILE" ]]; then
    echo "[radiomlBfix] $(date '+%F %T') Removing stale $PAUSE_FILE (run is starting)."
    rm -f "$PAUSE_FILE"
fi

run_job() {
    local name="$1"; shift
    local done_marker="$LOG_DIR/radiomlBfix_${name}.done"
    local log_file="$LOG_DIR/radiomlBfix_${name}.log"
    if [[ -f "$done_marker" ]]; then
        echo "[radiomlBfix] $(date '+%F %T') SKIP  $name (done marker exists)"
        return 0
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[radiomlBfix] $(date '+%F %T') PAUSED before $name — run stopped."
        exit 0
    fi
    echo "[radiomlBfix] $(date '+%F %T') ===== START $name ====="
    "$@" 2>&1 | tee -a "$log_file"
    local ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[radiomlBfix] $(date '+%F %T') ===== DONE  $name ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[radiomlBfix] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        exit 0
    else
        echo "[radiomlBfix] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
        exit "$ec"
    fi
}

echo "[radiomlBfix] $(date '+%F %T') System B run start (joint ${EPOCHS} ep, tag ${RUN_TAG})."

run_job joint python3 train/joint_vib.py \
    --dataset radioml --system B --lam 1.0 \
    --latent_channels 32 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs "$EPOCHS" --batch_size "$JOINT_BS" --no_head_warmup \
    --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 \
    --augment \
    --kd_lambda 0.0 --freeze_decoder --run_tag "$RUN_TAG" \
    --vae_ckpt checkpoints/vae_radioml_C32_auxconv0.5_pretrained.pt \
    --stop_file "$PAUSE_FILE" --resume

ckpt="checkpoints/joint_nohead_B_radioml_C32_beta0.01_lam1.0_${RUN_TAG}.pt"
outdir="results/tier1/radioml_systemB_${RUN_TAG}"
if [[ -f "$ckpt" && ! -f "$LOG_DIR/radiomlBfix_sweep.done" ]]; then
    mkdir -p "$outdir"
    echo "[radiomlBfix] $(date '+%F %T') sweeping System B C=32 (val) ..."
    python3 eval/snr_sweep.py --mode pipeline --system B --beta 0.01 --lam 1.0 \
        --dataset radioml --checkpoint "$ckpt" --latent_channels 32 \
        --split val --no_wandb --results_dir "$outdir" \
        2>&1 | tee -a "$LOG_DIR/radiomlBfix_sweep.log" | grep -E "SNR="
    touch "$LOG_DIR/radiomlBfix_sweep.done"
fi

echo "[radiomlBfix] $(date '+%F %T') System B run complete."
echo "[radiomlBfix] Result CSV: $outdir/eval_B_radioml_C32_beta0.01_lam1.0_val.csv"
