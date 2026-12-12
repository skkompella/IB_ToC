#!/usr/bin/env bash
# TEST-split evaluation of every model that appears in main_v5.tex
# (mentor comment, 2026-10-29: Tables I-III report validation accuracy and the
# LEO policy is calibrated on validation curves). Model selection stays on val;
# these numbers are for the paper tables only.
#   System-A / System-B SNR sweeps -> results/final_test/<tag>/eval_*.csv (no _val suffix)
#   capacity digital baseline       -> results/separation/<ds>_capacity_b<B>_test.csv
#   LEO pass (val curves, test data) -> results/leo_pass/leo_pass_B512_z-8.0dB_test.csv
# Follow: tail -f results/logs/test_split_eval.log
set -o pipefail
cd "$(dirname "$0")/.." || exit 1   # scripts/ lives one level below the repo root
source IB_env/bin/activate
CK=checkpoints
sweepA() {  # ds tag C ckpt
  local ds=$1 tag=$2 C=$3 ckpt=$4 out=results/final_test/$2
  mkdir -p "$out"
  if [[ -f "$out/eval_A_${ds}_C${C}_beta0.01.csv" ]]; then echo "[test] skip $tag C=$C"; return; fi
  echo "[test] $(date '+%F %T') A $ds $tag C=$C"
  python3 eval/snr_sweep.py --mode pipeline --system A --beta 0.01 --dataset "$ds" \
    --checkpoint "$CK/$ckpt" --latent_channels "$C" --split test --no_wandb \
    --results_dir "$out" 2>&1 | grep -E "SNR="
}
sweepB() {  # ds tag C ckpt
  local ds=$1 tag=$2 C=$3 ckpt=$4 out=results/final_test/$2
  mkdir -p "$out"
  echo "[test] $(date '+%F %T') B $ds $tag C=$C"
  python3 eval/snr_sweep.py --mode pipeline --system B --beta 0.01 --lam 1.0 --dataset "$ds" \
    --checkpoint "$CK/$ckpt" --latent_channels "$C" --split test --no_wandb \
    --results_dir "$out" 2>&1 | grep -E "SNR="
}
# --- Table I / II / III / VI-D models ---
sweepA eurosat eurosat_kd1.0T2 128 joint_nohead_A_eurosat_C128_beta0.01_conv_se_gap_kd1.0T2.pt
for C in 4 8 16 32 64 128; do
  sweepA eurosat eurosat_kd1.0T2_snrext20 $C joint_nohead_A_eurosat_C${C}_beta0.01_conv_se_gap_kd1.0T2_snrext20.pt
done
for C in 4 8 16; do
  sweepA eurosat eurosat_kd1.0T2_snrext15 $C joint_nohead_A_eurosat_C${C}_beta0.01_conv_se_gap_kd1.0T2_snrext15.pt
done
for C in 4 8 16 32 64 128; do
  sweepA resisc45 resisc45_kd1.0T4auxconv_mixraswa $C joint_nohead_A_resisc45_C${C}_beta0.01_conv_se_gap_kd1.0T4auxconv_mixraswa.pt
done
sweepA resisc45 resisc45_kd1.0T4auxconv_mixraswa_snrext20 128 joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T4auxconv_mixraswa_snrext20.pt
for C in 8 16 32 64; do
  sweepA radioml radioml_kd1.0T4 $C joint_nohead_A_radioml_C${C}_beta0.01_conv_se_gap_kd1.0T4.pt
done
sweepA radioml radioml_kd1.0T4_snrext20 32 joint_nohead_A_radioml_C32_beta0.01_conv_se_gap_kd1.0T4_snrext20.pt
# --- Table I baselines ---
sweepA eurosat  eurosat_scratchnoisy_A  128 nopretrain_A_eurosat_C128_beta0.01_conv_se_gap_scratchnoisy.pt
sweepA resisc45 resisc45_scratchnoisy_A 128 nopretrain_A_resisc45_C128_beta0.01_conv_se_gap_scratchnoisy.pt
sweepA radioml  radioml_scratchnoisy_A   32 nopretrain_A_radioml_C32_beta0.01_conv_se_gap_scratchnoisy.pt
sweepB eurosat  eurosat_systemB_frzdec  128 joint_nohead_B_eurosat_C128_beta0.01_lam1.0_frzdec.pt
sweepB resisc45 resisc45_systemB_frzdec 128 joint_nohead_B_resisc45_C128_beta0.01_lam1.0_frzdec.pt
sweepB radioml  radioml_systemB_frzdec   32 joint_nohead_B_radioml_C32_beta0.01_lam1.0_frzdec.pt
# --- Table III digital baseline (capacity) ---
for a in "eurosat 2048" "eurosat 8192" "resisc45 8192"; do set -- $a
  echo "[test] $(date '+%F %T') capacity $1 B=$2"
  python3 eval/practical_separation.py --dataset $1 --budget $2 --channel capacity --split test 2>&1 | grep -E "SNR|saved"
done
# --- LEO pass: policy from VAL curves, images from TEST split ---
echo "[test] $(date '+%F %T') LEO pass B=512 test"
python3 runtime/leo_demo.py --split test --scenario_tag B512_z-8.0dB_test \
  --fig_path results/plots/fig_leo_pass_demo_test.png 2>&1 | grep -vE "^\s*$" | tail -40
echo "[test] $(date '+%F %T') ALL DONE"
