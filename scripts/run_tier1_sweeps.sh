#!/usr/bin/env bash
#
# SNR sweeps (val split) for the Tier-1 experiment checkpoints.
# Output goes to results/tier1/<tag>/ — snr_sweep.py's CSV name does not
# include the run tag, so a per-tag results_dir prevents clobbering the
# baseline eval_A_C*_val.csv files in results/.
#
# Usage: ./scripts/run_tier1_sweeps.sh   (safe to re-run; each sweep is ~1-2 min)

set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate

SWEEPS=(
    "snrext20|4"
    "snrext20|8"
    "kd1.0T4|128"
    "nc1.0|4"
    "nc1.0|128"
    "mask0.25|4"
)

for s in "${SWEEPS[@]}"; do
    tag="${s%%|*}"
    C="${s#*|}"
    ckpt="checkpoints/joint_nohead_A_C${C}_beta0.01_conv_se_gap_${tag}.pt"
    outdir="results/tier1/${tag}"
    csvf="$outdir/eval_A_C${C}_beta0.01_val.csv"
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
echo "[sweeps] $(date '+%F %T') All Tier-1 sweeps done. CSVs in results/tier1/<tag>/"
