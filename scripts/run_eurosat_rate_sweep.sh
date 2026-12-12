#!/usr/bin/env bash
#
# EuroSAT rate-accuracy sweep — C in {4,8,16,32,64} (C=128 already done:
# kd1.0T2_snrext20, EXPERIMENTS.md §11.2). Per C: Stage-1 VAE pretrain ->
# Stage-3 joint (betashock + kd1.0T2 + extended SNR floor) -> val SNR sweep.
#
# Floor rule from the CIFAR campaign (finding 4 — floor scales with capacity):
#   C <= 16 -> snr_db_min -15 (tag kd1.0T2_snrext15)
#   C >= 32 -> snr_db_min -20 (tag kd1.0T2_snrext20)
#
# ~2.5-3 h per C on the 4050 (pretrain ~1.9 h + joint ~1 h) => ~14 h total.
#
# Usage:
#   nohup ./scripts/run_eurosat_rate_sweep.sh > results/logs/eurosat_rate_sweep.log 2>&1 &
# Pause: ./scripts/pause_tier1.sh (joint pauses at epoch boundary; pretrain drains;
#         re-run this script to resume — done markers + existing ckpts skip).

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-100}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[eurosat-rate] $(date '+%F %T') Removing stale $PAUSE_FILE (queue is starting)."
    rm -f "$PAUSE_FILE"
fi

for C in 64 32 16 8 4; do
    if (( C >= 32 )); then FLOOR=-20; TAG=kd1.0T2_snrext20; else FLOOR=-15; TAG=kd1.0T2_snrext15; fi

    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[eurosat-rate] $(date '+%F %T') PAUSED before C=$C — queue stopped."
        exit 0
    fi

    # ── Stage 1: pretrain (skip if checkpoint exists) ──
    vae_ckpt="checkpoints/vae_eurosat_C${C}_pretrained.pt"
    if [[ -f "$vae_ckpt" ]]; then
        echo "[eurosat-rate] $(date '+%F %T') SKIP pretrain C=$C (checkpoint exists)"
    else
        echo "[eurosat-rate] $(date '+%F %T') ===== START pretrain_C$C ====="
        python3 train/pretrain_vae.py --dataset eurosat --latent_channels "$C" \
            --epochs "$PRETRAIN_EPOCHS" --batch_size 128 \
            2>&1 | tee -a "$LOG_DIR/eurosat_pretrain_C${C}.log"
        ec=$?
        if [[ $ec -ne 0 ]]; then
            echo "[eurosat-rate] $(date '+%F %T') ===== FAILED pretrain_C$C (exit $ec) ====="
            exit "$ec"
        fi
        echo "[eurosat-rate] $(date '+%F %T') ===== DONE  pretrain_C$C ====="
    fi

    # ── Stage 3: joint (done marker) ──
    done_marker="$LOG_DIR/eurosat_rate_joint_C${C}.done"
    if [[ -f "$done_marker" ]]; then
        echo "[eurosat-rate] $(date '+%F %T') SKIP joint C=$C (done marker exists)"
    else
        echo "[eurosat-rate] $(date '+%F %T') ===== START joint_C$C (floor $FLOOR, tag $TAG) ====="
        python3 train/joint_vib.py \
            --dataset eurosat --system A --classifier_arch conv_se_gap \
            --latent_channels "$C" --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
            --epochs "$EPOCHS" --batch_size 64 --no_head_warmup \
            --weight_decay 1e-4 --label_smoothing 0.1 \
            --lr_encoder 1e-4 --lr_head 1e-3 \
            --augment --random_erasing 0.25 \
            --kd_lambda 1.0 --kd_T 2.0 --snr_db_min "$FLOOR" \
            --run_tag "$TAG" --stop_file "$PAUSE_FILE" --resume \
            2>&1 | tee -a "$LOG_DIR/eurosat_rate_joint_C${C}.log"
        ec=$?
        if [[ $ec -eq 3 ]]; then
            echo "[eurosat-rate] $(date '+%F %T') ===== PAUSED joint_C$C (resume saved) ====="
            exit 0
        elif [[ $ec -ne 0 ]]; then
            echo "[eurosat-rate] $(date '+%F %T') ===== FAILED joint_C$C (exit $ec) ====="
            exit "$ec"
        fi
        touch "$done_marker"
        echo "[eurosat-rate] $(date '+%F %T') ===== DONE  joint_C$C ====="
    fi

    # ── Sweep ──
    ckpt="checkpoints/joint_nohead_A_eurosat_C${C}_beta0.01_conv_se_gap_${TAG}.pt"
    outdir="results/tier1/eurosat_${TAG}"
    csv="$outdir/eval_A_eurosat_C${C}_beta0.01_val.csv"
    if [[ -f "$csv" ]]; then
        echo "[eurosat-rate] $(date '+%F %T') SKIP sweep C=$C (CSV exists)"
    elif [[ -f "$ckpt" ]]; then
        mkdir -p "$outdir"
        echo "[eurosat-rate] $(date '+%F %T') sweeping C=$C ($TAG, val) ..."
        python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
            --dataset eurosat --checkpoint "$ckpt" --latent_channels "$C" \
            --split val --no_wandb --results_dir "$outdir" \
            2>&1 | tee -a "$LOG_DIR/eurosat_rate_sweep_C${C}.log" | grep -E "SNR="
    else
        echo "[eurosat-rate] WARN: checkpoint missing, skipped sweep: $ckpt"
    fi
done

echo "[eurosat-rate] $(date '+%F %T') Rate-accuracy sweep complete."
echo "[eurosat-rate] CSVs: results/tier1/eurosat_kd1.0T2_snrext{15,20}/eval_A_eurosat_C*_beta0.01_val.csv"
