# EuroSAT deep-noise study: small-C robustness, receivers, and the capacity/repetition trade

**Date:** 2026-08-18 · **Split:** val (4,050) · **Data:** `eurosat_deepnoise_receiver_study.csv`
· **Summary also in:** EXPERIMENTS.md §11.4

## Context

The EuroSAT rate–accuracy sweep (EXPERIMENTS.md §11.3) showed a flat ∞-SNR curve
(96–97% from C=4 to C=128) but a steep −20 dB column (21% at C=4 → 95% at C=128).
Goal of this study: raise the −20 dB accuracy of the small bottlenecks
(C ∈ {4, 8, 16}), the way `--snr_db_min -20` raised C=128 from 77.3 → 95.0
(§11.2). Checkpoints used: `joint_nohead_A_eurosat_C{4,8,16}_beta0.01_conv_se_gap_
kd1.0T2_snrext15.pt` (rate-sweep winners) and freshly trained `_snrext20`
variants. Channel: AWGN after per-sample L2 power norm, as everywhere.

## Experiment 1 — training-side: extend the SNR floor to −20 (FAILED at small C)

Retrained C=4/8/16 with U(−20, 20) per-batch training SNR (same recipe
otherwise). −20 dB / ∞-SNR val accuracy, vs the −15-floor winners:

| C | −20 dB (−15 floor) | −20 dB (−20 floor) | ∞ (−15) | ∞ (−20) |
|---|---|---|---|---|
| 4  | 21.4 | 27.4 (+6.0) | 96.1 | 96.2 |
| 8  | 23.9 | **20.4 (−3.5)** | 97.0 | 96.6 |
| 16 | 40.1 | 45.3 (+5.2) | 96.8 | 96.6 |

**Conclusion: CIFAR finding 4 (the capacity wall) replicates on EuroSAT.**
Below C≈32 the wider training floor buys ≤6 pp (negative at C=8), vs +17.7 pp
at C=128. Training exposure cannot create redundancy the latent has no
dimensions for. The −15-floor checkpoints remain the winners at C=8/16.

## Experiment 2 — eval-side repetition: transmit the same latent K times

Two receivers compared on the SAME checkpoints (snrext15), no retraining.
`logit_avg` = classify each noisy copy, average the K logits (what
`eval/snr_sweep.py --n_realizations` implements). `mrc` = average the K
received noisy latents FIRST, classify once (repetition coding + coherent
combining; effective SNR gain +10log10 K). Cost of both: K× bandwidth and
K× transmit energy — only iso-bandwidth comparisons are fair.

−20 dB, val accuracy (%):

| C | K=1 | logit K=4 | logit K=16 | MRC K=4 | MRC K=16 |
|---|---|---|---|---|---|
| 4  | ~21 | 24.5 | 24.4 | 49.6 | **86.5** |
| 8  | ~25 | 21.4 | 16.4 | 64.2 | **95.9** |
| 16 | ~41 | 57.5 | 72.0 | 86.8 | **96.7** |

At −10 dB both receivers converge (≈96–97% by K=4; full grid in the CSV).

### Why the receivers differ (precise statement)

Logit averaging converges, as K grows, to the accuracy of the **expected
logits under the noise distribution** — a per-model ceiling. That limit can be
above K=1 (C=16: 41 → 72), barely above (C=4: plateau at ~24 by K=4), or
**below** it (C=8: 25 → 16 — under extreme noise the features collapse toward
an attractor pattern whose argmax is confidently wrong, while individual noisy
draws occasionally land right by chance; averaging removes exactly that
variance). MRC instead raises the actual input SNR, returning the network to
an operating regime it was trained for — no ceiling except the link budget.
Receiver-theory moral: combine in the signal domain, before the nonlinearity.

### Falsification check (is MRC honest?)

If MRC is pure physics, MRC(snr, K) must equal single-shot at snr+10log10(K).
Measured on the C=8 model:

| MRC point | observed | single-shot @ effective SNR | Δ |
|---|---|---|---|
| (−20 dB, K=16) | 95.9 | 95.75 @ −8 dB | 0.15 |
| (−20 dB, K=4)  | 64.2 | 63.56 @ −14 dB | 0.64 |
| (−10 dB, K=4)  | 96.9 | 96.77 @ −4 dB | 0.13 |

Every point of the gain is accounted for by the effective-SNR formula; there
is no unexplained accuracy.

## Headline finding — iso-bandwidth equivalence at −20 dB

Accuracy tracks the TOTAL symbol budget, nearly independent of the
capacity/repetition split:

| total symbols | as capacity (K=1) | as repetition (MRC) |
|---|---|---|
| 1024 | C=64: **87.7** | C=4·K16: 86.5 · C=16·K4: 86.8 |
| 2048 | C=128: **95.0** | C=8·K16: **95.9** |
| 4096 | — | C=16·K16: 96.7 |

Implications for the paper: (1) the link-adaptive transmitter gains a second,
retraining-free knob (repetition factor K) — a single small checkpoint plus
repetition matches the largest model at equal bandwidth in deep noise;
(2) present repetition results ONLY in the iso-bandwidth frame (it is a
bandwidth/energy trade, not free accuracy); (3) assumptions: iid noise across
the K uses (AWGN + interleaving), identical retransmitted latent
(deterministic encoder at eval), latency ×K; gains shrink under correlated
interference or block fading.

## Reproduce

Training-side: `train/joint_vib.py --dataset eurosat --latent_channels {4,8,16}
... --snr_db_min -20 --run_tag kd1.0T2_snrext20` (full flags in
`run_eurosat_rate_sweep.sh`). Eval-side: logit averaging via
`eval/snr_sweep.py --n_realizations K`; MRC per the snippet in EXPERIMENTS.md
§11.4 (TODO: add `--combine {logits,mrc}` to snr_sweep.py so figures come from
the pipeline). Sweep CSVs: `results/tier1/eurosat_kd1.0T2_snrext{15,20}/`.
