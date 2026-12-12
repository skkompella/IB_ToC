#!/usr/bin/env bash
#
# RadioML rate sweep — completes the RF rate-accuracy curve around the C=32
# trial point (§17): C in {8, 16, 64} -> R = C/128 = 1/16, 1/8, 1/2
# (k = 16C symbols per 1024-sample frame; C=32 / R=1/4 already done).
#
# Per C: aux-CE Stage-1 pretrain + joint (betashock + kd1.0 T=4 + RF aug)
# + val SNR sweep. Teacher (resnet18_radioml_teacher.pt, 95.20%) is shared —
# it must already exist. ~6 h per C on the 4050 -> ~18 h total.
#
# Jobs (done-markers in results/logs/radioml_C{C}_{pretrain,joint,sweep}.done)
#
# Usage:
#   nohup ./scripts/run_radioml_rate_sweep.sh > results/logs/radioml_rate_sweep.log 2>&1 &
# Pause: ./scripts/pause_tier1.sh (joint pauses at epoch boundary; re-run to resume)

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

if [[ ! -f data/radioml/X_train.npy ]]; then
    echo "[radiomlrs] data/radioml/X_train.npy missing — run data/prepare_radioml.py first."
    exit 1
fi
if [[ ! -f checkpoints/resnet18_radioml_teacher.pt ]]; then
    echo "[radiomlrs] shared teacher checkpoint missing — run the C=32 trial first."
    exit 1
fi

C_LIST="${C_LIST:-8 16 64}"
EPOCHS="${EPOCHS:-150}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-100}"
PRE_BS="${PRE_BS:-128}"
JOINT_BS="${JOINT_BS:-128}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[radiomlrs] $(date '+%F %T') Removing stale $PAUSE_FILE (sweep is starting)."
    rm -f "$PAUSE_FILE"
fi

run_job() {
    local name="$1"; shift
    local done_marker="$LOG_DIR/radioml_${name}.done"
    local log_file="$LOG_DIR/radioml_${name}.log"
    if [[ -f "$done_marker" ]]; then
        echo "[radiomlrs] $(date '+%F %T') SKIP  $name (done marker exists)"
        return 0
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[radiomlrs] $(date '+%F %T') PAUSED before $name — sweep stopped."
        exit 0
    fi
    echo "[radiomlrs] $(date '+%F %T') ===== START $name ====="
    "$@" 2>&1 | tee -a "$log_file"
    local ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[radiomlrs] $(date '+%F %T') ===== DONE  $name ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[radiomlrs] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        echo "[radiomlrs] Re-run ./scripts/run_radioml_rate_sweep.sh to continue."
        exit 0
    else
        echo "[radiomlrs] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
        exit "$ec"
    fi
}

echo "[radiomlrs] $(date '+%F %T') Rate sweep start: C in {$C_LIST} (pretrain ${PRETRAIN_EPOCHS} ep, joint ${EPOCHS} ep each)."

for C in $C_LIST; do
    run_job "C${C}_pretrain" python3 train/pretrain_vae.py \
        --dataset radioml --latent_channels "$C" \
        --epochs "$PRETRAIN_EPOCHS" --batch_size "$PRE_BS" \
        --aux_head conv --aux_cls_weight 0.5

    run_job "C${C}_joint" python3 train/joint_vib.py \
        --dataset radioml --system A --classifier_arch conv_se_gap \
        --latent_channels "$C" --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
        --epochs "$EPOCHS" --batch_size "$JOINT_BS" --no_head_warmup \
        --weight_decay 1e-4 --label_smoothing 0.1 \
        --lr_encoder 1e-4 --lr_head 1e-3 \
        --augment \
        --kd_lambda 1.0 --kd_T 4.0 --run_tag kd1.0T4 \
        --vae_ckpt "checkpoints/vae_radioml_C${C}_auxconv0.5_pretrained.pt" \
        --stop_file "$PAUSE_FILE" --resume

    ckpt="checkpoints/joint_nohead_A_radioml_C${C}_beta0.01_conv_se_gap_kd1.0T4.pt"
    outdir="results/tier1/radioml_kd1.0T4"
    if [[ -f "$ckpt" && ! -f "$LOG_DIR/radioml_C${C}_sweep.done" ]]; then
        mkdir -p "$outdir"
        echo "[radiomlrs] $(date '+%F %T') sweeping kd1.0T4 C=${C} (val) ..."
        python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
            --dataset radioml --checkpoint "$ckpt" --latent_channels "$C" \
            --split val --no_wandb --results_dir "$outdir" \
            2>&1 | tee -a "$LOG_DIR/radioml_C${C}_sweep.log" | grep -E "SNR="
        touch "$LOG_DIR/radioml_C${C}_sweep.done"
    fi
done

echo "[radiomlrs] $(date '+%F %T') Rate sweep complete."
echo "[radiomlrs] CSVs: results/tier1/radioml_kd1.0T4/eval_A_radioml_C{8,16,32,64}_beta0.01_val.csv"
