#!/usr/bin/env bash
#
# System B improvement matrix — honest baselines + levers to close the A-B gap.
# All jobs are JOINT-ONLY (no SNR sweeps): the metric is best val acc at inf.
#
# References to beat/compare (val, inf):
#   EuroSAT  A winner 97.1 | B: none yet          -> job 1 = honest baseline
#   RESISC45 A winner 92.4 | B co-adapted 86.9(§21)-> job 2 = honest baseline
#   RadioML  A 94.2        | B frzdec 88.3 (§22)  -> jobs 3-5 = levers
#
# Jobs (done-markers results/logs/bmatrix_*.done):
#   1. eurosat_frzdec    EuroSAT B C=128, frozen decoder, no KD       (~1.5 h)
#   2. resisc45_frzdec   RESISC45 B C=128, frozen decoder, no KD      (~6.5 h)
#      (honest rerun of the co-adapted §21 run; same augment set)
#   3. radioml_frzdec_kd     frzdec + KD T=4 (KD-in-B newly wired)    (~3 h)
#   4. radioml_frzdec_headinit frzdec + classifier warm-started from
#      the 95.2% teacher (--head_ckpt; NOTE: drops --no_head_warmup so
#      the ckpt name is joint_B_... not joint_nohead_B_...)           (~3 h)
#   5. radioml_lam10     TRAINABLE decoder anchored by lam=10, no KD  (~3 h)
#
# Every checkpoint must pass the legibility probe (teacher on x_hat >>
# chance) before its number is quoted — run scratchpad probes afterwards.
#
# Usage:
#   nohup ./run_systemB_matrix.sh > results/logs/systemB_matrix.log 2>&1 &

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[bmatrix] $(date '+%F %T') Removing stale $PAUSE_FILE."
    rm -f "$PAUSE_FILE"
fi

run_job() {
    local name="$1"; shift
    local done_marker="$LOG_DIR/bmatrix_${name}.done"
    local log_file="$LOG_DIR/bmatrix_${name}.log"
    if [[ -f "$done_marker" ]]; then
        echo "[bmatrix] $(date '+%F %T') SKIP  $name (done marker exists)"
        return 0
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[bmatrix] $(date '+%F %T') PAUSED before $name — matrix stopped."
        exit 0
    fi
    echo "[bmatrix] $(date '+%F %T') ===== START $name ====="
    "$@" 2>&1 | tee -a "$log_file"
    local ec=$?
    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        acc=$(grep -oE "Best val acc: [0-9.]+%" "$log_file" | tail -1)
        echo "[bmatrix] $(date '+%F %T') ===== DONE  $name (${acc}) ====="
    elif [[ $ec -eq 3 ]]; then
        echo "[bmatrix] $(date '+%F %T') ===== PAUSED $name ====="
        exit 0
    else
        echo "[bmatrix] $(date '+%F %T') ===== FAILED $name (exit $ec) ====="
        exit "$ec"
    fi
}

COMMON_B="--system B --lam 1.0 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
--epochs $EPOCHS --weight_decay 1e-4 --label_smoothing 0.1 \
--lr_encoder 1e-4 --lr_head 1e-3 --stop_file $PAUSE_FILE --resume"

echo "[bmatrix] $(date '+%F %T') Matrix start (5 jobs, ~17 h)."

# 1. EuroSAT honest B baseline
run_job eurosat_frzdec python3 train/joint_vib.py $COMMON_B \
    --dataset eurosat --latent_channels 128 --batch_size 128 --no_head_warmup \
    --augment --random_erasing 0.25 \
    --kd_lambda 0.0 --freeze_decoder --run_tag frzdec \
    --vae_ckpt checkpoints/vae_eurosat_C128_pretrained.pt

# 2. RESISC45 honest B baseline (rerun of co-adapted §21)
run_job resisc45_frzdec python3 train/joint_vib.py $COMMON_B \
    --dataset resisc45 --latent_channels 128 --batch_size 32 --no_head_warmup \
    --augment --random_erasing 0.25 --randaugment \
    --kd_lambda 0.0 --freeze_decoder --run_tag frzdec \
    --vae_ckpt checkpoints/vae_resisc45_C128_pretrained.pt

# 3. RadioML lever: KD-in-B (newly wired)
run_job radioml_frzdec_kd python3 train/joint_vib.py $COMMON_B \
    --dataset radioml --latent_channels 32 --batch_size 128 --no_head_warmup \
    --augment \
    --kd_lambda 1.0 --kd_T 4.0 --freeze_decoder --run_tag frzdec_kd \
    --vae_ckpt checkpoints/vae_radioml_C32_auxconv0.5_pretrained.pt

# 4. RadioML lever: teacher-warm-started classifier (no KD)
run_job radioml_frzdec_headinit python3 train/joint_vib.py $COMMON_B \
    --dataset radioml --latent_channels 32 --batch_size 128 \
    --augment \
    --kd_lambda 0.0 --freeze_decoder --run_tag frzdec_headinit \
    --head_ckpt checkpoints/resnet18_radioml_teacher.pt \
    --vae_ckpt checkpoints/vae_radioml_C32_auxconv0.5_pretrained.pt

# 5. RadioML lever: trainable decoder anchored by lam=10 (no KD)
run_job radioml_lam10 python3 train/joint_vib.py \
    --system B --lam 10.0 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs "$EPOCHS" --weight_decay 1e-4 --label_smoothing 0.1 \
    --lr_encoder 1e-4 --lr_head 1e-3 --stop_file "$PAUSE_FILE" --resume \
    --dataset radioml --latent_channels 32 --batch_size 128 --no_head_warmup \
    --augment \
    --kd_lambda 0.0 --run_tag lam10 \
    --vae_ckpt checkpoints/vae_radioml_C32_auxconv0.5_pretrained.pt

echo "[bmatrix] $(date '+%F %T') Matrix complete."
grep -hoE "DONE  [a-z0-9_]+ \(Best val acc: [0-9.]+%\)" "$LOG_DIR"/../logs/systemB_matrix.log 2>/dev/null | tail -5
