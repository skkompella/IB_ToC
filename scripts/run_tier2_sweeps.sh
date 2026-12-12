#!/usr/bin/env bash
#
# SNR sweeps (val split) for the Tier-2 experiment checkpoints.
# Output: results/tier1/<tag>/ (same layout as Tier-1; CSV names include C,
# so the kd1.0T4 sweep at C=4..64 coexists with Tier-1's C=128 file).
#
# Usage: ./scripts/run_tier2_sweeps.sh   (safe to re-run; skips missing checkpoints)

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate

# Each entry: "tag|C|done-marker". The marker gates sweeping so a checkpoint
# still being trained (best-so-far saves exist mid-run) is never swept early.
SWEEPS=(
    "kd1.0T4_snrext20|128|tier2_F1_kdsnrext_C128"
    "kd1.0T4|4|tier2_F2_kd_C4"
    "kd1.0T4|8|tier2_F2_kd_C8"
    "kd1.0T4|16|tier2_F2_kd_C16"
    "kd1.0T4|32|tier2_F2_kd_C32"
    "kd1.0T4|64|tier2_F2_kd_C64"
    "snrext15|4|tier2_F3_snrext15_C4"
)

for s in "${SWEEPS[@]}"; do
    IFS='|' read -r tag C marker <<< "$s"
    ckpt="checkpoints/joint_nohead_A_C${C}_beta0.01_conv_se_gap_${tag}.pt"
    outdir="results/tier1/${tag}"
    csvf="$outdir/eval_A_C${C}_beta0.01_val.csv"
    if [[ -n "$marker" && ! -f "results/logs/${marker}.done" ]]; then
        echo "[sweeps] SKIP $tag C=$C — training not finished (no ${marker}.done)"
        continue
    fi
    if [[ ! -f "$ckpt" ]]; then
        echo "[sweeps] SKIP $tag C=$C — checkpoint missing: $ckpt"
        continue
    fi
    if [[ -f "$csvf" && "$csvf" -nt "$ckpt" ]]; then
        echo "[sweeps] SKIP $tag C=$C — sweep up to date"
        continue
    fi
    mkdir -p "$outdir"
    echo "[sweeps] $(date '+%F %T') sweeping $tag C=$C ..."
    python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 \
        --checkpoint "$ckpt" --latent_channels "$C" \
        --split val --no_wandb --results_dir "$outdir" \
        2>&1 | grep -E "SNR|acc" | tail -12
done
echo "[sweeps] $(date '+%F %T') All Tier-2 sweeps done."
