#!/usr/bin/env bash
#
# Tier-4 queue — task-aware pretraining + free levers (System A, conv_se_gap).
# Basis: deep-research round 2 (RESEARCH_ACCURACY_IMPROVEMENTS.md) + Tier-3
# saturation: KD tuning topped out at 89.92% inf-SNR (kd1.0T2, C=128).
#
# Job kinds:
#   joint    — Stage-3 fine-tune (train/joint_vib.py) + integrated val sweep
#   pretrain — Stage-1 aux-CE VAE pretrain (train/pretrain_vae.py), no sweep
#   teacher  — clean ResNet-18 retrain (train/train_resnet_baseline.py), no sweep
#
# Ranked cheapest-shot-at-90% first:
#   1. H1_swa_C128      kd1.0T2 + SWA                 tag: kd1.0T2_swa
#   2. H2_auxpre_C4     Stage-1 conv-aux pretrain (E5, alpha=0.5)
#   3. H2_auxpre_C8     "
#   4. H2_auxpre_C128   "
#   5. H3_auxjoint_C4   aux VAE + snrext15 recipe     tag: auxpre_snrext15
#   6. H3_auxjoint_C8   aux VAE + combo15 recipe      tag: auxpre_kd1.0T4_snrext15
#   7. H3_auxjoint_C128 aux VAE + kd1.0T2 + SWA       tag: auxpre_kd1.0T2_swa
#   8. H4_teacherNoLS   no-label-smoothing teacher (E8)
#   9. H5_kdnoLS_C128   kd1.0T2 + SWA + noLS teacher  tag: kd1.0T2_noLS_swa
#  10. H6_kdgate_C128   combo20 + KD-SNR gate (E7)    tag: kd1.0T4_snrext20_gate10
#  (11. H7_sam_C128     SAM rho=0.05 — ~5 h, 2x step cost; commented out)
#
# Usage:
#   nohup ./scripts/run_tier4_queue.sh > results/logs/tier4_queue.log 2>&1 &
#
# Pause (graceful, next epoch boundary):  ./scripts/pause_tier1.sh
# Resume: re-run this script — finished jobs skip via .done markers, a
#         half-trained joint job continues from its saved epoch (--resume).

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root

source IB_env/bin/activate

EPOCHS="${EPOCHS:-150}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-100}"
LOG_DIR=results/logs
PAUSE_FILE=results/PAUSE
NOLS_TEACHER=checkpoints/resnet18_cifar10_noLS.pt
mkdir -p "$LOG_DIR"

if [[ -f "$PAUSE_FILE" ]]; then
    echo "[tier4] $(date '+%F %T') Removing stale $PAUSE_FILE (queue is starting)."
    rm -f "$PAUSE_FILE"
fi

BASE_FLAGS=(--system A --classifier_arch conv_se_gap
            --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10
            --epochs "$EPOCHS" --no_head_warmup
            --weight_decay 1e-4 --label_smoothing 0.1
            --lr_encoder 1e-4 --lr_head 1e-3
            --augment --random_erasing 0.25
            --stop_file "$PAUSE_FILE" --resume)

# Each entry: "kind|job_name|C|tag|extra flags"
# (pretrain/teacher jobs leave tag empty; aux VAE ckpts are named by pretrain_vae.py)
JOBS=(
    "joint|H1_swa_C128|128|kd1.0T2_swa|--kd_lambda 1.0 --kd_T 2.0 --swa"
    "pretrain|H2_auxpre_C4|4||--aux_head conv --aux_cls_weight 0.5"
    "pretrain|H2_auxpre_C8|8||--aux_head conv --aux_cls_weight 0.5"
    "pretrain|H2_auxpre_C128|128||--aux_head conv --aux_cls_weight 0.5"
    "joint|H3_auxjoint_C4|4|auxpre_snrext15|--snr_db_min -15 --vae_ckpt checkpoints/vae_C4_auxconv0.5_pretrained.pt"
    "joint|H3_auxjoint_C8|8|auxpre_kd1.0T4_snrext15|--kd_lambda 1.0 --kd_T 4.0 --snr_db_min -15 --vae_ckpt checkpoints/vae_C8_auxconv0.5_pretrained.pt"
    "joint|H3_auxjoint_C128|128|auxpre_kd1.0T2_swa|--kd_lambda 1.0 --kd_T 2.0 --swa --vae_ckpt checkpoints/vae_C128_auxconv0.5_pretrained.pt"
    "teacher|H4_teacherNoLS|-|noLS|--label_smoothing 0.0 --augment --random_erasing 0.25 --run_tag noLS"
    "joint|H5_kdnoLS_C128|128|kd1.0T2_noLS_swa|--kd_lambda 1.0 --kd_T 2.0 --swa --kd_teacher $NOLS_TEACHER"
    "joint|H6_kdgate_C128|128|kd1.0T4_snrext20_gate10|--kd_lambda 1.0 --kd_T 4.0 --snr_db_min -20 --kd_snr_gate_db -10"
    # "joint|H7_sam_C128|128|kd1.0T2_sam|--kd_lambda 1.0 --kd_T 2.0 --sam_rho 0.05"
)

echo "[tier4] $(date '+%F %T') Queue start: ${#JOBS[@]} jobs (joint ${EPOCHS} ep, pretrain ${PRETRAIN_EPOCHS} ep)."
echo "[tier4] Pause with: ./scripts/pause_tier1.sh   (takes effect at the next epoch boundary)"

for job in "${JOBS[@]}"; do
    IFS='|' read -r kind name C tag extra <<< "$job"
    done_marker="$LOG_DIR/tier4_${name}.done"
    log_file="$LOG_DIR/tier4_${name}.log"

    if [[ -f "$done_marker" ]]; then
        echo "[tier4] $(date '+%F %T') SKIP  $name (done marker exists)"
        continue
    fi
    if [[ -f "$PAUSE_FILE" ]]; then
        echo "[tier4] $(date '+%F %T') PAUSED before $name — queue stopped."
        exit 0
    fi

    echo "[tier4] $(date '+%F %T') ===== START $name ($kind) ====="
    echo "[tier4]   C=$C tag=$tag flags: $extra"

    case "$kind" in
      pretrain)
        # shellcheck disable=SC2086
        python3 train/pretrain_vae.py --latent_channels "$C" \
            --epochs "$PRETRAIN_EPOCHS" $extra 2>&1 | tee -a "$log_file"
        ec=$?
        ;;
      teacher)
        # shellcheck disable=SC2086
        python3 train/train_resnet_baseline.py $extra 2>&1 | tee -a "$log_file"
        ec=$?
        ;;
      joint)
        # shellcheck disable=SC2086
        python3 train/joint_vib.py "${BASE_FLAGS[@]}" --latent_channels "$C" \
            --run_tag "$tag" $extra 2>&1 | tee -a "$log_file"
        ec=$?
        ;;
      *)
        echo "[tier4] ERROR: unknown job kind '$kind'"; ec=1
        ;;
    esac

    if [[ $ec -eq 0 ]]; then
        touch "$done_marker"
        echo "[tier4] $(date '+%F %T') ===== DONE  $name ====="
        if [[ "$kind" == "joint" ]]; then
            # --- integrated sweep: results are complete when the job is ---
            ckpt="checkpoints/joint_nohead_A_C${C}_beta0.01_conv_se_gap_${tag}.pt"
            outdir="results/tier1/${tag}"
            if [[ -f "$ckpt" ]]; then
                mkdir -p "$outdir"
                echo "[tier4] $(date '+%F %T') sweeping $tag C=$C ..."
                python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
                    --checkpoint "$ckpt" --latent_channels "$C" \
                    --split val --no_wandb --results_dir "$outdir" \
                    2>&1 | grep -E "SNR=" | tail -10
            else
                echo "[tier4] WARN: checkpoint missing, skipped sweep: $ckpt"
            fi
        fi
    elif [[ $ec -eq 3 ]]; then
        echo "[tier4] $(date '+%F %T') ===== PAUSED $name (resume state saved) ====="
        echo "[tier4] Queue stopped. Re-run ./scripts/run_tier4_queue.sh to continue."
        exit 0
    else
        echo "[tier4] $(date '+%F %T') ===== FAILED $name (exit $ec, see $log_file) ====="
    fi
done

echo "[tier4] $(date '+%F %T') All Tier-4 jobs complete."
echo "[tier4] Refresh reports:  python3 eval/aggregate_results.py && python3 eval/plot_experiment_figures.py"
