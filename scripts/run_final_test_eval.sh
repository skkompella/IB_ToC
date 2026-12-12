#!/usr/bin/env bash
#
# FINAL TEST-SPLIT evaluation for the paper table.
#
# Reads results/final_winners.txt (lines: "<tag> <C>") and runs the SNR sweep
# on the held-out TEST split for each entry, into results/final_test/<tag>/.
#
# IMPORTANT: test-split numbers are for the FINAL paper table only. All model
# selection / hyperparameter decisions stay on the validation split.
#
# Usage:
#   ./scripts/run_final_test_eval.sh                       # full manifest
#   ONLY="kd1.0T4 128" ./scripts/run_final_test_eval.sh    # single entry override

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate

MANIFEST=results/final_winners.txt
echo "[final] TEST-split evaluation — paper numbers only; selection stays on val."

entries() {
    if [[ -n "${ONLY:-}" ]]; then
        echo "$ONLY"
    else
        grep -vE '^\s*(#|$)' "$MANIFEST"
    fi
}

entries | while read -r tag C; do
    ckpt="checkpoints/joint_nohead_A_C${C}_beta0.01_conv_se_gap_${tag}.pt"
    outdir="results/final_test/${tag}"
    csvf="$outdir/eval_A_C${C}_beta0.01.csv"   # no _val suffix on test split
    if [[ ! -f "$ckpt" ]]; then
        echo "[final] SKIP $tag C=$C — checkpoint missing: $ckpt"
        continue
    fi
    if [[ -f "$csvf" && "$csvf" -nt "$ckpt" ]]; then
        echo "[final] SKIP $tag C=$C — test sweep up to date"
        continue
    fi
    mkdir -p "$outdir"
    echo "[final] $(date '+%F %T') TEST sweep: $tag C=$C ..."
    python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
        --checkpoint "$ckpt" --latent_channels "$C" \
        --split test --no_wandb --results_dir "$outdir" \
        2>&1 | grep -E "SNR|acc" | tail -12
done
echo "[final] Done. Aggregate with:"
echo "  python3 eval/aggregate_results.py --experiments_dir results/final_test --out_prefix results/leaderboard_test"
