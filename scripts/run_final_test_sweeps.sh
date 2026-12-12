#!/usr/bin/env bash
# Test-split confirmation: SNR sweeps of every champion checkpoint on the
# held-out TEST split (all headline numbers to date are val). Output:
# results/final_test/<name>/eval_*_test.csv
set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate
mkdir -p results/final_test results/logs

sweep() {  # name system dataset C ckpt [lam]
    local name=$1 sys=$2 ds=$3 C=$4 ckpt=$5 lam=${6:-}
    local outdir="results/final_test/$name"
    [[ -f "$outdir/.done" ]] && { echo "[test] SKIP $name"; return 0; }
    mkdir -p "$outdir"
    local lamflag=""; [[ -n "$lam" ]] && lamflag="--lam $lam"
    echo "[test] $(date '+%F %T') START $name"
    python3 eval/snr_sweep.py --mode pipeline --system "$sys" --beta 0.01 $lamflag \
        --dataset "$ds" --checkpoint "checkpoints/$ckpt" --latent_channels "$C" \
        --split test --no_wandb --results_dir "$outdir" 2>&1 | grep -E "SNR=(-20|inf)" \
        | sed "s/^/[$name] /"
    touch "$outdir/.done"
    echo "[test] $(date '+%F %T') DONE $name"
}

sweep cifar_A_combo    A cifar10  128 joint_nohead_A_C128_beta0.01_conv_se_gap_kd1.0T4_snrext20.pt
sweep cifar_A_ceiling  A cifar10  128 joint_nohead_A_C128_beta0.01_conv_se_gap_kd1.0T2.pt
sweep eurosat_A        A eurosat  128 joint_nohead_A_eurosat_C128_beta0.01_conv_se_gap_kd1.0T2_snrext20.pt
sweep resisc45_A       A resisc45 128 joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T4auxconv_mixraswa.pt
sweep resisc45_A_ext   A resisc45 128 joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T4auxconv_mixraswa_snrext20.pt
sweep radioml_A        A radioml  32  joint_nohead_A_radioml_C32_beta0.01_conv_se_gap_kd1.0T4_snrext20.pt
sweep imagenette_A     A imagenette 128 joint_nohead_A_imagenette_C128_beta0.01_conv_se_gap_kd1.0T2.pt
sweep eurosat_B        B eurosat  128 joint_nohead_B_eurosat_C128_beta0.01_lam1.0_frzdec.pt 1.0
sweep resisc45_B       B resisc45 128 joint_nohead_B_resisc45_C128_beta0.01_lam1.0_frzdec.pt 1.0
sweep radioml_B        B radioml  32  joint_nohead_B_radioml_C32_beta0.01_lam1.0_frzdec.pt 1.0

echo "[test] $(date '+%F %T') ALL TEST SWEEPS COMPLETE"
