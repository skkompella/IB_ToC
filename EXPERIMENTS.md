# EXPERIMENTS.md — Accuracy-improvement campaign (methods + results)

**Self-contained handoff.** A fresh chat can pick up the campaign from this file
alone. Project spec and hard constraints: `CLAUDE.md`. Literature basis and
verified claims behind each experiment: `RESEARCH_ACCURACY_IMPROVEMENTS.md`.
Machine-readable results: `results/leaderboard.{md,csv}` (regenerate with
`python3 eval/aggregate_results.py`).

**Goal:** raise System-A top-1 accuracy across the accuracy-vs-SNR curve —
(i) the ∞-SNR ceiling (baseline 89.3% at C=128; references: JFS end-to-end
90.0%, clean ResNet-18 upper bound 91.8%), (ii) low-SNR robustness (−20…−10 dB),
(iii) the small-C low-rate points. All selection on the **val split** (10k);
test split is reserved for the final paper table via `scripts/run_final_test_eval.sh`.

**Status at last update (2026-08-15):** Tiers 1–3 complete (all 8 Tier-3 jobs
done + swept). Campaign max: **kd1.0T2 @ C=128 → 89.92% ∞-SNR** — KD tuning
saturated just under the 90% mark (finding 7 confirmed). Winners manifest
re-derived (§6). Tier 4 (§9) implements the next levers from deep-research
round 2: task-aware Stage-1 pretraining (confirmed recipe), SWA, KD-SNR gate,
no-LS teacher. Check with `scripts/status_experiments.sh`.

---

## 1. Common experimental setup

Every experiment is Stage-3 joint VIB fine-tuning (`train/joint_vib.py`) of the
**same** pretrained VAE checkpoints (`checkpoints/vae_C{C}_pretrained.pt`),
System A (classify the noisy latent directly), `conv_se_gap` head, with the
**betashock winning recipe** held fixed:

```
--system A --classifier_arch conv_se_gap
--beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10     # β-shock: hold 0.1 (ep 1-10),
                                                          # legacy cosine → 0.01 by ep 150
--epochs 150 --no_head_warmup                             # head from random init
--weight_decay 1e-4 --label_smoothing 0.1
--lr_encoder 1e-4 --lr_head 1e-3                          # AdamW, differential LRs
--augment --random_erasing 0.25
```

- Data: CIFAR-10 upsampled to 64×64, [0,1], 40k/10k/10k split, seed 42.
- Channel: AWGN after per-sample L2 power norm; training SNR ~ U(min,20) per
  batch (min = −10 unless the experiment changes it); val at each fixed SNR.
- Eval: `eval/snr_sweep.py --split val`, SNR ∈ {−20,−10,−3,0,1,3,5,10,20,∞} dB.
- Baseline = the `jfsparity_betashock` checkpoints (the repo's headline results).
- One knob per run (combos only after each knob was measured alone).
- Naming: run tag → `checkpoints/joint_nohead_A_C{C}_beta0.01_conv_se_gap_{tag}.pt`,
  sweeps → `results/tier1/{tag}/eval_A_C{C}_beta0.01_val.csv`.
- ~2.2–2.8 h per 150-epoch run on the local RTX 4050 (6 GB).

## 2. The experimental knobs (methods)

All implemented as flags in `train/joint_vib.py` (defaults = off = baseline):

**E1 — Extended-SNR training** (`--snr_db_min -20` or `-15`; tags `snrext20`,
`snrext15`). Widens the per-batch training SNR range from U(−10,20) to
U(min,20). Hypothesis: fixes the −20 dB collapse, which no published work
covers (literature floor ≈ −6 dB). Motivated by open question 4 of the
research report.

**E2 — Knowledge distillation from the clean teacher** (`--kd_lambda 1.0
--kd_T 4.0`; tag `kd1.0T4`). Adds
`λ_KD · T² · KL(softmax(teacher(x)/T) ‖ softmax(ŷ/T))` to the VIB loss.
Teacher = the frozen clean-image ResNet-18 upper bound
(`checkpoints/resnet18_cifar10_cifar10_baseline.pt`, 91.7% val), fed the same
(augmented) clean image; the student classifies the noisy latent. Teacher is
kept outside the pipeline module, so checkpoints remain drop-in compatible
with `eval/snr_sweep.py` and `runtime/`. Basis: RKD-SC (arXiv:2508.02148).

**E3 — Noise-consistency regularizer** (`--nc_lambda 1.0`; tag `nc1.0`).
Adds `λ_NC · KL(p(y|z_clean) ‖ p(y|z_noisy))` — a second, clean-channel pass of
the same latent through the head, clean posterior detached as target.
Monte-Carlo form of the Fisher-information channel regularizer
(arXiv:2503.12907).

**E4 — Latent-channel masking** (`--latent_mask_p 0.25`; tag `mask0.25`).
Train-only: each latent channel independently zeroed with prob p before power
normalization (≥1 channel always kept; channel layer re-normalizes power).
MAE-inspired robustness augmentation.

**Combos** (Tier 2–3): E2+E1 (`kd1.0T4_snrext20`, `kd1.0T4_snrext15`) — KD for
the ceiling, extended SNR for the noise floor. **KD tuning** (Tier 3):
`kd0.5T4` (λ=0.5), `kd1.0T2` (T=2) at C=128, targeting >90% ∞-SNR.

## 3. Campaign structure

| Tier | Queue script | Jobs | Status |
|---|---|---|---|
| 1 | `scripts/run_tier1_queue.sh` | E1@C4,C8 · E2@C128 · E3@C4,C128 · E4@C4 | DONE |
| 2 | `scripts/run_tier2_queue.sh` | E2+E1@C128 · E2@C4,8,16,32,64 · E1(−15)@C4 | DONE |
| 3 | `scripts/run_tier3_queue.sh` | combo@C16(−15),C64,C32(−20),C8(−15),C4(−15),C16(−20) · kd0.5T4@C128 · kd1.0T2@C128 | DONE |
| 4 | `scripts/run_tier4_queue.sh` | swa@C128 · aux-CE pretrain+joint@C4,C8,C128 · noLS-teacher KD@C128 · KD-SNR-gate@C128 | ready (§9) |

Floor rule for Tier-3 combos: −15 for C≤16, −20 for C≥32 (from finding 4);
C=16 run both ways to locate the crossover.

## 4. Results — full val sweeps (top-1 %, all completed runs)

Columns: SNR dB → −20 −10 −3 0 1 3 5 10 20 ∞ | mean of the 10 points.

### C=4 (0.0156 bpp)
| run | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 15.6 | 64.5 | 87.4 | 87.7 | 88.0 | 88.1 | 87.8 | 88.1 | 88.1 | 88.1 | 78.36 |
| **snrext15** | 22.2 | 68.6 | 87.2 | 87.7 | 87.7 | 87.6 | 87.9 | 87.8 | 87.9 | 88.0 | **79.27** |
| kd1.0T4_snrext15 | 19.3 | 67.3 | 87.4 | 88.0 | 88.2 | 88.3 | 88.3 | 88.3 | 88.4 | 88.4 | 79.19 |
| kd1.0T4 | 16.5 | 65.1 | 87.6 | 88.0 | 88.5 | 88.1 | 88.1 | 88.4 | 88.4 | 88.5 | 78.74 |
| snrext20 | 21.3 | 61.3 | 85.2 | 86.1 | 86.0 | 86.4 | 86.4 | 86.4 | 86.4 | 86.4 | 77.20 |
| nc1.0 | 15.1 | 60.6 | 87.0 | 87.4 | 87.3 | 87.6 | 87.4 | 87.6 | 87.7 | 87.7 | 77.53 |
| mask0.25 | 12.5 | 30.4 | 74.6 | 83.6 | 84.8 | 84.8 | 84.9 | 85.0 | 85.0 | 85.1 | 71.06 |

### C=8 (0.0312 bpp)
| run | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 16.9 | 78.1 | 88.5 | 88.7 | 88.8 | 88.7 | 88.7 | 88.9 | 88.9 | 88.9 | 80.50 |
| **kd1.0T4_snrext15** | 22.8 | 82.6 | 88.4 | 88.4 | 88.6 | 88.7 | 88.6 | 88.6 | 88.7 | 88.7 | **81.42** |
| kd1.0T4 | 21.1 | 80.8 | 88.8 | 88.9 | 88.9 | 88.9 | 89.1 | 89.0 | 89.1 | 89.1 | 81.36 |
| snrext20 | 25.3 | 83.6 | 87.5 | 87.6 | 87.6 | 87.7 | 87.8 | 87.7 | 87.8 | 87.8 | 81.05 |

### C=16 (0.0625 bpp) — anomaly resolved by combo20
| run | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **kd1.0T4_snrext20** | 40.0 | 88.0 | 88.8 | 89.0 | 88.9 | 88.9 | 89.0 | 89.0 | 89.1 | 89.1 | **83.97** |
| baseline | 37.2 | 87.7 | 88.8 | 88.7 | 88.8 | 88.8 | 88.8 | 89.0 | 88.9 | 88.9 | 83.56 |
| kd1.0T4 | 26.2 | 88.0 | 89.0 | 89.1 | 89.2 | 89.4 | 89.3 | 89.4 | 89.4 | 89.4 | 82.84 |
| kd1.0T4_snrext15 | 21.7 | 87.9 | 88.9 | 88.8 | 88.9 | 89.1 | 89.0 | 89.0 | 89.1 | 89.1 | 82.14 |

### C=32 (0.125 bpp)
| run | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 33.8 | 88.0 | 88.3 | 88.5 | 88.3 | 88.5 | 88.5 | 88.5 | 88.5 | 88.5 | 82.94 |
| kd1.0T4 | 42.7 | 88.9 | 89.3 | 89.2 | 89.3 | 89.3 | 89.1 | 89.3 | 89.3 | 89.3 | 84.58 |
| **kd1.0T4_snrext20** | 62.2 | 88.6 | 88.8 | 89.1 | 89.1 | 89.2 | 89.1 | 89.1 | 89.1 | 89.1 | **86.36** |

### C=64 (0.25 bpp)
| run | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 71.5 | 87.6 | 88.5 | 88.5 | 88.5 | 88.4 | 88.5 | 88.5 | 88.5 | 88.5 | 86.69 |
| kd1.0T4 | 67.4 | 88.8 | 89.2 | 89.4 | 89.4 | 89.4 | 89.4 | 89.4 | 89.4 | 89.5 | 87.14 |
| **kd1.0T4_snrext20** | 79.9 | 88.9 | 89.1 | 89.1 | 89.2 | 89.1 | 89.1 | 89.1 | 89.1 | 89.1 | **88.16** |

### C=128 (0.5 bpp)
| run | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 79.9 | 88.9 | 89.0 | 89.2 | 89.3 | 89.3 | 89.3 | 89.3 | 89.3 | 89.3 | 88.28 |
| **kd1.0T2** | 80.6 | 89.3 | 89.8 | 89.9 | 89.8 | 89.9 | 89.9 | 89.9 | 89.9 | **89.92** | 88.90 |
| kd1.0T4 | 75.7 | 89.3 | 89.7 | 89.7 | 89.8 | 89.8 | 89.8 | 89.9 | 89.9 | 89.9 | 88.34 |
| kd0.5T4 | 77.2 | 89.1 | 89.2 | 89.3 | 89.4 | 89.3 | 89.3 | 89.4 | 89.4 | 89.5 | 88.12 |
| **kd1.0T4_snrext20** | **87.5** | 89.2 | 89.5 | 89.4 | 89.5 | 89.4 | 89.4 | 89.4 | 89.4 | 89.4 | **89.22** |
| nc1.0 | 80.6 | 88.9 | 88.9 | 88.9 | 88.9 | 88.9 | 88.9 | 88.9 | 89.0 | 89.0 | 88.08 |

## 5. Findings (numbered, with evidence)

1. **KD from the clean teacher raises the ∞-SNR ceiling at every C**
   (+0.22…+0.98 pp; best single point 89.86% at C=128 — the campaign maximum).
   Cost: −20 dB accuracy at large C (−4 pp at C=64/128) — clean-teacher targets
   conflict with a noise-destroyed latent.
2. **Extended-SNR training rescues the deep-negative regime**, at a ~1–2 pp
   high-SNR tax when used alone. Novel territory — no published system trains
   below −10 dB.
3. **KD + extended-SNR is complementary and dominates the baseline.** C=128
   combo beats baseline at all 10 SNR points (−20: 87.5 vs 79.9; mean 89.22 vs
   88.28). C=32: mean +3.4, −20 dB +28.4 (33.8→62.2, largest single gain).
   C=64 combo matches baseline-C=128's −20 dB point (79.9) at **half the rate**
   — key result for the link-adaptive story.
4. **The SNR floor must scale with capacity.** At C=4/8, floor −15 beats −20
   (C=4 @−10 dB: 68.6 vs 61.3) and removes the ceiling tax; large C tolerates
   −20. Tiny latents can't serve both regimes.
5. **Noise-consistency (Fisher-style) adds nothing on top of per-batch SNR
   sampling** (≤±0.7 everywhere). Citable negative: noise-aware training
   already absorbs the effect. **Latent masking is harmful at small C**
   (−34 pp at C=4/−10 dB). Both dropped after Tier-1.
6. **C=16 anomaly resolved by the −20 combo**: `kd1.0T4_snrext20` beats the
   unusually strong baseline on mean (83.97 vs 83.56) and at −20 dB (40.0 vs
   37.2) while also raising ∞ (89.1 vs 88.9). The floor rule from finding 4
   bends at C=16: with KD attached, −20 works where −15 fails (21.7).
7. **KD tuning saturated just under 90%** (confirmed). `kd1.0T2` is the new
   campaign max: **89.92% ∞-SNR** (T=2 beats T=4 at every SNR point incl.
   −20 dB: 80.6 vs 75.7 — sharper teacher targets carry no low-SNR tax at
   λ=1). `kd0.5T4` (89.46) shows λ matters more than T. The head/VAE
   saturate near ~89.9 under recon-only pretraining — the live lever is
   task-aware Stage-1 pretraining (research F1, recipe now confirmed 3-0;
   see §9 Tier 4).

## 6. Current winners (val, mean over 10-point sweep) — `results/final_winners.txt`

Final (Tier-3 complete, re-derived 2026-08-15):

| C | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| winner | snrext15 | kd1.0T4_snrext15 | kd1.0T4_snrext20 | kd1.0T4_snrext20 | kd1.0T4_snrext20 | kd1.0T4_snrext20 |
| mean | 79.27 | 81.42 | 83.97 | 86.36 | 88.16 | 89.22 |

The KD+extended-SNR combo wins everywhere except C=4 (where plain snrext15
edges it, 79.27 vs 79.19 — KD adds nothing to the tiniest latent). Ceiling
caveat: at C=128 `kd1.0T2` holds the best single point (∞ 89.92) but loses on
mean (88.90) — if the paper needs the max-∞ operating point, cite kd1.0T2
alongside the combo winner.

## 7. Reproducing / continuing the campaign

```bash
./status_experiments.sh                     # queue states, epoch progress, ETA, GPU
python3 eval/aggregate_results.py           # -> results/leaderboard.{md,csv} (Δ vs baseline)
python3 eval/plot_experiment_figures.py     # -> results/plots/fig_acc_vs_snr_C*_experiments.png
./pause_tier1.sh                            # graceful pause at next epoch boundary (any tier)
nohup ./scripts/run_tier3_queue.sh > results/logs/tier3_queue.log 2>&1 &   # resume (skips .done jobs)
python3 -m pytest tests/ -q                 # 31 regression tests (CPU, ~3 s)
python3 runtime/check_library.py --ckpt_tag kd1.0T4   # verify a family works in runtime/
./run_final_test_eval.sh                    # TEST-split sweeps of final_winners.txt (paper only)
```

New experiment = add a job line to a queue script (`"name|C|tag|extra flags"`
in tier-3 format, which auto-sweeps on completion). Pause/resume is built into
`train/joint_vib.py` (`results/PAUSE` stop-file → `*_resume.pt` → `--resume`).

## 8. File map

- Training knobs: `train/joint_vib.py` (E1–E4 flags, KD teacher, pause/resume)
- Queues: `run_tier{1,2,3}_queue.sh` (tier-3 has integrated sweeps);
  sweeps: `run_tier{1,2}_sweeps.sh` (idempotent, marker-gated)
- Checkpoints: `checkpoints/joint_nohead_A_C{C}_beta0.01_conv_se_gap_{tag}.pt`
  (+ `vae_C{C}_pretrained.pt` warm starts, `resnet18_cifar10_cifar10_baseline.pt` teacher)
- Sweep CSVs: baseline `results/eval_A_C{C}_beta0.01_val.csv`;
  experiments `results/tier1/{tag}/eval_A_C{C}_beta0.01_val.csv`
- Per-epoch training CSVs: `results/logs/joint_nohead_*_{tag}.csv`
  (20 cols incl. `train_kd`,`train_nc`; baseline CSVs have 18)
- Reports: `results/leaderboard.{md,csv}`, figures in `results/plots/`
- Research basis + tier summaries: `RESEARCH_ACCURACY_IMPROVEMENTS.md`
- Tests: `tests/` (pytest in `IB_env`)

## 9. Tier 4 — task-aware pretraining + free levers (queued)

Basis: deep-research round 2 (2026-08-15, see research doc §"Deep-research
round 2") + Tier-3 saturation (finding 7). New knobs, all default-off:

**E5 — Task-aware Stage-1 pretraining, conv aux head** (`pretrain_vae.py
--aux_head conv --aux_cls_weight 0.5`; ckpt `vae_C{C}_auxconv0.5_pretrained.pt`).
Confirmed 3-0 recipe (arXiv 2402.08267): lightweight conv classifier attached
**directly on the latent** (aux-enc placement beat deeper placements), weight
α=0.5 relative to the main loss, **recon+KL kept** (dropping recon destabilizes
training), head discarded after Stage 1. Replaces the old linear probe
(`--aux_head linear`, stale `vae_C128_auxcls_pretrained.pt` from June). Targets
the recon-only-pretraining saturation at ~89.9.

**E6 — SWA** (`joint_vib.py --swa [--swa_start_frac 0.75]`; tag suffix `_swa`).
Averages weights over the last 25% of epochs + BN recalibration pass; saved in
the standard checkpoint format (drop-in for `eval/` + `runtime/`). ~Free;
published CIFAR-scale gains ~0.2–0.4 pp (Izmailov 2018, unverified claim).

**E7 — KD-SNR gate** (`--kd_snr_gate_db -10`). Zeroes the KD term for batches
whose sampled SNR is below the gate — directly targets the measured −20 dB KD
tax (finding 1) so KD and snrext can combine without conflict.

**E8 — no-label-smoothing teacher** (`train_resnet_baseline.py
--label_smoothing 0.0` → `resnet18_cifar10_noLS...pt`). The current teacher was
trained with LS=0.1; label-smoothed teachers are reported to distill worse
(NeurIPS "When does label smoothing help?", unverified claim — cheap ablation).

**Eval-only: K-realization averaging** (`snr_sweep.py --n_realizations K`,
CSV suffix `_K{K}`). Averages logits over K independent channel draws =
repetition coding; uses K× bandwidth, so reported as a separate link-adaptive
operating point, never mixed into headline curves.

Queue (`scripts/run_tier4_queue.sh`, ranked cheapest-shot-at-90% first):
H1 swa@C128 (kd1.0T2+swa) → H2 aux-pretrain C4/C8/C128 → H3 aux-joint C4
(snrext15), C8 (combo15), C128 (kd1.0T2+swa) → H4 noLS teacher → H5 kd-noLS
@C128 → H6 kd-gate@C128 (combo20 + gate −10) → H7 SAM (optional, commented
out, 2× step cost).

**Tier-4 interim results (2026-08-16):** H1 SWA = null at C=128 (SWA 89.88 vs
best-epoch 89.90 val; sweep ties kd1.0T2 at ∞ 89.92) — citable negative, weight
averaging is absorbed by the cosine-annealed recipe. H2 aux-pretrains done for
C4/C8/C128. Queue PAUSED before H3 for the ImageNette trial (resume:
`rm -f results/PAUSE && nohup ./scripts/run_tier4_queue.sh > results/logs/tier4_queue.log 2>&1 &`).

## 10. ImageNette 128×128 trial (2026-08-16) — the pipeline scales

Dataset support added (`--dataset imagenette` in pretrain/joint/baseline/sweep;
`data/registry.py` dispatch; dataset-slugged checkpoint/CSV names; CIFAR names
unchanged). VAE is fully convolutional → 128×128 gives an 8×8 latent; **C=128
preserves the CIFAR C=128 compression ratio exactly** (latent dims / source
dims = 1/6; 0.5 latent dims per pixel). Recipe: best CIFAR recipe as-is
(betashock + kd1.0T2), teacher = ImageNet-pretrained ResNet-18 fine-tuned on
clean 128px ImageNette (94.4% val = clean ceiling). ~6 h total on the 4050
(teacher 3.5 min / pretrain 3.8 h @ bs32 / joint 2.1 h @ bs32).

| SNR (dB) | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ |
|---|---|---|---|---|---|---|---|---|---|---|
| val acc (%) | 29.3 | 82.5 | 83.6 | 83.3 | 83.6 | 83.4 | 83.3 | 83.5 | 83.6 | **83.7** |

Findings: (i) the CIFAR signature transfers — flat accuracy −3 dB → ∞ and
graceful −10 dB degradation; (ii) −20 dB collapses as expected (recipe trains
U(−10,20); no snrext floor applied); (iii) ceiling gap is **10.7 pp** (83.7 vs
94.4) vs CIFAR's ~2 pp — untuned recipe + only 9.5k train images (4× less than
CIFAR) + from-scratch encoder vs ImageNet-pretrained teacher. Obvious levers if
pursued: aux-CE Stage-1 pretraining (E5), snrext floor for the −20 regime,
recipe retune (β/LR/epochs were CIFAR-tuned), more pretrain epochs.
Artifacts: `checkpoints/{vae_imagenette_C128_pretrained,resnet18_imagenette_teacher,
joint_nohead_A_imagenette_C128_beta0.01_conv_se_gap_kd1.0T2}.pt`,
`results/tier1/imagenette_kd1.0T2/eval_A_imagenette_C128_beta0.01_val.csv`,
runner `scripts/run_imagenette_trial.sh`, tests `tests/test_imagenette_scale.py`.

## 11. EuroSAT trial (2026-08-16) — headline result: 97.0% over the channel

EuroSAT RGB (27k Sentinel-2 images, 10 land-cover classes, native 64×64;
seeded 70/15/15 split = 18,900/4,050/4,050). Runs the existing CIFAR-resolution
configuration: **C=128, 4×4 latent = 1/6 compression** (0.5 latent dims/pixel).
Same best recipe (betashock + kd1.0T2), teacher = ImageNet-pretrained ResNet-18
on clean EuroSAT → **98.37% val (clean ceiling)**. Trial: teacher 2.5 min /
pretrain 1.9 h / joint 1.0 h on the 4050 (`scripts/run_eurosat_trial.sh`).

| SNR (dB) | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ |
|---|---|---|---|---|---|---|---|---|---|---|
| val acc (%) | 77.3 | 96.9 | 97.0 | 97.0 | 97.1 | 97.0 | 97.0 | 97.1 | 97.1 | **97.1** |

Findings: (i) **best ceiling-gap of all three datasets: 1.3 pp** (97.1 vs
98.37) — tighter than CIFAR (~2 pp) and far tighter than ImageNette (10.7 pp);
(ii) essentially flat 96.9–97.1% across the entire −10 dB → ∞ band; −20 dB
degrades gracefully to 77.3% without any snrext floor; (iii) context: the
from-scratch no-channel EuroSAT benchmark (arXiv:2510.15527, 11.2M params) is
97.23% — our 2.1M-param System A matches it to within 0.2 pp **while
classifying a 1/6-compressed latent over a noisy channel**; (iv) bpp_kl 0.19
(vs the 0.5 dim bound) — the KL bound says the latent is using well under its
dimensional capacity. Tactical framing for the paper: satellite imagery
classified over a bandwidth-constrained, low-SNR link — directly answers the
reviewers' military-relevance criticism.
Artifacts: `checkpoints/{vae_eurosat_C128_pretrained,resnet18_eurosat_teacher,
joint_nohead_A_eurosat_C128_beta0.01_conv_se_gap_kd1.0T2}.pt`,
`results/tier1/eurosat_kd1.0T2/eval_A_eurosat_C128_beta0.01_val.csv`,
loader `data/eurosat.py`, runner `scripts/run_eurosat_trial.sh`.

### 11.1 Verification audit (2026-08-17) — result confirmed real

Six mechanical checks against the artifacts (not the code's intentions):

1. **Split integrity**: seeded 70/15/15 split reproduced — sizes exactly
   18,900/4,050/4,050, all pairwise overlaps zero, union covers all 27k images.
2. **Val purity**: val loader transform chain is `[ToTensor]` only — val/test
   never see augmentation.
3. **Duplicates**: MD5 over all 27,000 files — zero exact duplicates in the
   dataset, zero crossing split boundaries.
4. **Channel physics at eval**: measured empirically on the latent — signal
   power normalized to 1.000 (the L2 power constraint working), requested vs
   empirical SNR agrees to 0.01 dB (at −10 dB the noise power is 10x the
   signal). A bypassed channel would score ~97% at −20 dB; it scores 77%.
5. **Independent recompute** (manual eval loop, no snr_sweep code): val ∞-SNR
   97.06% vs 97.05% reported; low-SNR points within noise-realization
   variance (±0.7 pp at −20 dB).
6. **Held-out TEST split** (4,050 images; never used for training or model
   selection): **∞ 97.21% / 0 dB 97.16% / −10 dB 96.99% / −20 dB 76.89%** —
   slightly ABOVE val at every point → no selection overfitting; the test
   number is reportable in the paper.

Caveats to state in the paper: (a) EuroSAT tiles derive from larger Sentinel-2
scenes, so geographically adjacent near-duplicate patches can straddle a random
split — this is the standard protocol (Helber 98.57% and arXiv:2510.15527
97.23% both use random splits), so comparisons are apples-to-apples; say
"seeded random split, standard protocol" explicitly. (b) Headline val numbers
use val-selected checkpoints (campaign-wide convention); the test-split check
above shows this costs nothing here.

### 11.2 Extended-SNR variant (2026-08-17) — flat 95–97% from −20 dB to ∞

`kd1.0T2_snrext20` (same recipe + `--snr_db_min -20`), sweep in
`results/tier1/eurosat_kd1.0T2_snrext20/`:

| SNR (dB) | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ |
|---|---|---|---|---|---|---|---|---|---|---|
| val acc (%) | **95.0** | 96.9 | 97.0 | 97.1 | 97.1 | 97.0 | 97.0 | 97.1 | 97.1 | 97.0 |

Findings: (i) **−20 dB: 77.3 → 95.0 (+17.7 pp) at ~zero ceiling cost**
(∞: 97.0 vs 97.1) — far stronger than the CIFAR analogue (finding 3: +7.6 pp
at C=128), consistent with EuroSAT's global-texture nature (GAP over 16 latent
positions averages the noise down for global features); (ii) the curve is now
essentially flat across the ENTIRE −20 dB → ∞ range — 42 dB of channel
dynamic range at ≤2.1 pp total accuracy variation, at 1/6 compression;
(iii) bpp_kl rose 0.19 → 0.46 — the encoder spends more of the latent's
capacity on noise-robust encoding to survive −20 dB; (iv) held-out TEST split
confirms: ∞ 96.72 / −10 96.67 / −20 **94.59** (within 0.4 pp of val at every
point). New EuroSAT winner (dominates the baseline; mean over sweep ~96.8 vs
~95.1). This is the headline operating point for the paper's tactical story.

### 11.3 Rate–accuracy sweep (2026-08-18) — C ∈ {4…128}, val split

`scripts/run_eurosat_rate_sweep.sh`: per-C Stage-1 pretrain + joint (kd1.0T2 +
capacity-scaled floor: −15 for C≤16, −20 for C≥32, per CIFAR finding 4) +
sweep. CSVs in `results/tier1/eurosat_kd1.0T2_snrext{15,20}/`.

| C | bpp | floor | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4   | 0.0156 | −15 | 21.4 | 75.4 | 95.6 | 95.8 | 96.0 | 96.0 | 96.0 | 96.0 | 96.1 | 96.1 | 86.42 |
| 8   | 0.0312 | −15 | 23.9 | 91.0 | 96.8 | 97.0 | 96.9 | 97.1 | 97.0 | 97.0 | 97.0 | **97.0** | 89.07 |
| 16  | 0.0625 | −15 | 40.1 | 96.2 | 96.8 | 96.7 | 96.8 | 96.8 | 96.8 | 96.8 | 96.8 | 96.8 | 91.06 |
| 32  | 0.125  | −20 | 63.9 | 96.3 | 96.4 | 96.5 | 96.5 | 96.5 | 96.4 | 96.5 | 96.5 | 96.5 | 93.20 |
| 64  | 0.25   | −20 | 87.7 | 96.7 | 96.9 | 96.9 | 96.9 | 96.9 | 96.9 | 96.9 | 96.9 | 96.9 | 95.96 |
| 128 | 0.5    | −20 | **95.0** | 96.9 | 97.0 | 97.1 | 97.1 | 97.0 | 97.0 | 97.1 | 97.1 | 97.1 | **96.82** |

Findings: (i) **the ∞-SNR rate–accuracy curve is essentially flat**: 96.1% at
C=4 (0.0156 bpp — latent is 1/192 of source dims) up to 97.1% at C=128; C=8
already matches C=128's ceiling (97.0 at 1/96 of source dims); (ii) **rate
buys low-SNR robustness, not high-SNR accuracy** — the −20 dB column climbs
monotonically 21.4 → 95.0 with C, the cleanest demonstration yet that extra
latent capacity is spent as channel-code-like redundancy (cf. the bpp_kl
observation in §11.2); (iii) mean-over-sweep rises monotonically with C →
the link-adaptive selection rule (pick largest C fitting the bandwidth budget)
is validated on EuroSAT without retraining anything; (iv) the −10 dB knee
sits between C=8 (91.0) and C=16 (96.2) — the natural "minimum robust rate"
operating point for the paper.

### 11.4 Small-C deep-noise study (2026-08-18) — capacity wall + receiver combining

Full write-up with context, per-K grids at both SNRs, falsification check, and
reproduction commands: `results/eurosat_deepnoise_receiver_study.md`; raw data:
`results/eurosat_deepnoise_receiver_study.csv`.

**(a) Training-side: −20 floor retrains at C ∈ {4,8,16}** (tag
`kd1.0T2_snrext20`, same recipe as §11.2, pretrains reused). −20 dB / ∞:
C=16: 45.3 / 96.6 (was 40.1 / 96.8); C=8: 20.4 / 96.6 (was 23.9 / 97.0 — the
−20 point got WORSE); C=4: 27.4 / 96.2 (was 21.4 / 96.1). **CIFAR finding 4
replicates on EuroSAT**: below C≈32 the −20 floor buys ≤6 pp (or negative) vs
+17.7 pp at C=128 — training exposure cannot create redundancy the latent has
no dimensions for. The −15-floor models remain the winners at C=8/16 (mean);
C=4 marginally prefers −20 (mean 87.08 vs 86.42).

**(b) Eval-side repetition, two receivers** (snrext15 checkpoints, val,
K channel uses of the same latent; bandwidth-equivalent dims = C·16·K):

| | −20 dB, K=1 | K=4 (logit avg) | K=16 (logit avg) | K=4 (MRC) | K=16 (MRC) |
|---|---|---|---|---|---|
| C=4  | 21 | 24.5 | 24.4 | 49.6 | **86.5** |
| C=8  | 25 | 21.4 | 16.4 | 64.2 | **95.9** |
| C=16 | 41 | 57.5 | 72.0 | 86.8 | **96.7** |

MRC = average the K received noisy latents BEFORE the classifier (maximal-
ratio combining; effective SNR +10log10 K). Logit averaging converges (as
K grows) to the accuracy of the EXPECTED logits under the noise distribution —
a per-model ceiling that can sit above K=1 (C=16: 41→72), barely above it
(C=4: 21→24, plateaus by K=4), or even BELOW it (C=8: 25→16 — the expected
features collapse toward an attractor pattern that is confidently wrong, while
single draws occasionally land right by chance). Symbol-domain combining has
no such ceiling: it raises the actual input SNR, matching single-shot accuracy
at snr+10log10(K) to within ~0.3 pp (verified: MRC(−20,K=16)=95.9 vs
single-shot(−8)=95.75). At −10 dB both receivers converge (~96–97 at K≥4).

**(c) Iso-bandwidth equivalence — accuracy tracks TOTAL received symbols,
nearly independent of the capacity/repetition split** (−20 dB, val):

| total symbols | as capacity | as repetition (MRC) |
|---|---|---|
| 1024 | C=64 K=1: **87.7** | C=4 K=16: 86.5 · C=16 K=4: 86.8 |
| 2048 | C=128 K=1: **95.0** | C=8 K=16: **95.9** |
| 4096 | — | C=16 K=16: 96.7 |

Paper implication: the link-adaptive transmitter gains a SECOND knob —
repetition factor K — with no retraining and no new checkpoints. A C=8 model
plus 16× repetition matches the C=128 model at identical bandwidth at −20 dB,
so the bottleneck library can trade storage (one small model) against the
full-capacity model. `eval/snr_sweep.py --n_realizations` implements both
receivers via `--combine {logits,mrc}` (DONE 2026-08-19; MRC =
`SystemA.forward_mrc`, MRC CSVs get a `*_K{K}mrc` suffix). Reproduction:

```bash
python3 eval/snr_sweep.py --mode pipeline --system A \
    --checkpoint checkpoints/joint_nohead_A_eurosat_C4_beta0.01_conv_se_gap_kd1.0T2_snrext15.pt \
    --latent_channels 4 --beta 0.01 --dataset eurosat --split val \
    --n_realizations 4 --combine mrc --no_wandb
# −20 dB: 48.4 (study: 49.6) · −10 dB: 95.3 (study: 95.7) — within noise-draw
# variance of the study numbers; implementation validated.
```

## 12. LEO-pass demo (2026-08-19) — 2-D (C, K) link adaptation

`runtime/leo_demo.py` turns §11.4's finding into a running system: a simulated
LEO pass (h=550 km, min elevation 10°, SNR = zenith −8 dB minus free-space
path-loss delta → −18.4…−8 dB over 600 s) where each timestep the transmitter
picks **(C, K)** — bottleneck width from the `kd1.0T2_snrext20` EuroSAT library
plus MRC repetition factor — maximizing predicted accuracy subject to
`16·C·K ≤ B_avail`. Prediction = measured K=1 val curves
(`results/tier1/eurosat_kd1.0T2_snrext20/`) interpolated at the MRC effective
SNR `snr + 10log10(K)` (`AccuracyTable` + `CKPolicy` in
`runtime/link_adaptive.py`); reported accuracy is **measured** by real MRC
inference (`LinkAdaptiveSystem.infer_ck`) on the val split. Baselines on the
same images: 1-D max-C (K=1) and fixed C ∈ {128, 8} (K=1).

```bash
python3 runtime/leo_demo.py                                   # headline, B_avail=512
python3 runtime/leo_demo.py --B_avail 2048 --fig_path results/plots/fig_leo_pass_demo_B2048.png
python3 runtime/leo_demo.py --jam_window 240 360 --jam_depth_db 15 \
    --fig_path results/plots/fig_leo_pass_demo_jam.png        # EW companion
python3 runtime/leo_demo.py --replot results/leo_pass/leo_pass_B512_z-8.0dB.csv  # re-render only
```

Results (val, 60 steps × 256 images, pass-mean / worst-step top-1 %):

| scenario | 2-D (C,K) | 1-D max-C | fixed C=8 | fixed C=128 |
|---|---|---|---|---|
| B=512 (headline) | **93.1 / 77.7** | 92.6 / 73.1 | 66.9 / 26.6 | infeasible |
| B=2048 | 96.7 / 94.5 | 96.8 / 94.1 | 66.8 / 25.8 | 96.8 / 93.4 |
| B=512 + 15 dB jam (240–360 s) | 81.4 / 32.0 | 81.3 / 34.8 | 50.7 / 10.9 | infeasible |

Findings: (i) the policy visibly walks the (C, K) surface — (C=16, K=2) at
zenith, (C=8, K=4) mid-pass, (C=4, K=8) at the horizon — all at exactly 512
symbols; (ii) at B=512 the 2-D policy dominates 1-D max-C on the worst step
(+4.7 pp) and mean (+0.5 pp); the margin is modest because the snrext20-trained
C=32 is itself robust to −18 dB — the 2-D knob matters most when the library
lacks a deep-noise-trained width for the budget; (iii) both adaptive schemes
crush fixed designs (+26 pp mean vs C=8; C=128 cannot operate at all under the
constrained budget); (iv) under −24 dB effective jamming the policy's
prediction clamps at the −20 dB measurement floor (documented
`AccuracyTable` limitation) and 2-D ≈ 1-D — measuring below −20 dB would be
needed to adapt meaningfully there. Artifacts:
`results/leo_pass/leo_pass_*.csv`, `results/plots/fig_leo_pass_demo{,_B2048,_jam}.{png,pdf}`;
tests `tests/test_leo_pass.py` (14 CPU tests: policy, geometry, MRC, wiring).

## 13. RESISC45 + MSTAR dataset setup (2026-08-30) — no training yet

Two new datasets wired in for the multi-dataset generality push (one more
strong satellite benchmark + a SAR modality for variety). Data downloaded,
loaders + registry entries + tests added; `num_classes` is now threaded from
`DATASET_META` through `joint_vib.py`, `pretrain_vae.py` (aux head),
`train_resnet_baseline.py`, and `snr_sweep.load_pipeline` (default 10 —
existing checkpoints and the CIFAR-only legacy scripts `pretrain_heads.py` /
`scratch_joint.py` untouched).

**RESISC45** (`--dataset resisc45`): 31,500 aerial scene images, 45 classes,
256×256 RGB → 128×128 (8×8 latent, same C/256 rate as ImageNette). Source:
torchgeo HF mirror `isaaccorley/resisc45` (`data/NWPU-RESISC45{,.zip}`) with
the published Neumann et al. 2019 train/val/test split files
(18,900/6,300/6,300 — citable, not a random split). Augment: Resize(144) +
RandomCrop(128) + H/V flips (aerial = flip-invariant, eurosat convention).

**MSTAR SOC-10** (`--dataset mstar`): SAR ATR chips, 10 vehicle classes,
158×158 grayscale (replicated to 3ch so the RGB VAE is unchanged) →
CenterCrop(128). Canonical SOC protocol: train = 17° depression (2,747),
test = 15° (2,425, official — never mixed); val = seeded 15% carve-out of the
17° set (2,334/413). Augment: RandomCrop(128) only (no flips — SAR
azimuth/shadow geometry). Source: HF mirror `Ca111/WST_DRFSL_MSTAR`
(~34 MB; its readme documents the SOC collections). The zip ships a stray
`.ipynb_checkpoints` duplicate chip that `download_mstar` now purges.
**Paper caveat:** cite the AFRL/DARPA SDMS public release as origin; register
at SDMS for the official files before submission. Small-data warning: 2.3k
train images is well below the ~20k threshold where the from-scratch encoder
saturates (cf. ImageNette's 10.7 pp gap) — treat MSTAR as a stress test.

Artifacts: `data/{resisc45,mstar}.py`, registry entries
(img_size 128 / latent_hw 8 / num_classes 45 and 10),
`tests/test_new_datasets.py` (7 CPU tests). Full suite: 68 pass.

## 14. RESISC45 trial (2026-08-31) — 90.0% over the channel, 45 classes

Recipe as-is from the CIFAR winner (betashock + kd1.0T2), C=128 @ 128px
(8×8 latent, R=1/6). Teacher = ImageNet-pretrained ResNet-18 fine-tuned on
clean 128px RESISC45: **95.06% val (clean ceiling)**, 7 min. Stage-1 pretrain
8.0 h (100 ep, PSNR 26.2 dB / SSIM 0.72); joint 4.3 h (150 ep) on the 4050
(`scripts/run_resisc45_trial.sh`).

| SNR (dB) | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ |
|---|---|---|---|---|---|---|---|---|---|---|
| val acc (%) | 3.4 | 78.6 | 89.3 | 90.0 | 89.7 | 89.9 | 90.0 | 90.0 | 89.96 | **89.96** |

Findings: (i) the signature replicates a fourth time — flat −3 dB → ∞,
graceful −10 dB, collapse at −20 (recipe trains U(−10,20), no snrext floor);
(ii) ceiling gap **5.1 pp** (90.0 vs 95.06) — between EuroSAT/CIFAR (~1.3–2)
and ImageNette (10.7), consistent with 45 fine-grained classes + untuned
recipe at 18.9k train images; (iii) −20 dB is near chance (2.2% for 45
classes) — the kd+snrext20 combo that rescued CIFAR/EuroSAT −20 dB is the
obvious next run if deep-noise numbers are wanted. Split = published
Neumann et al. 18,900/6,300/6,300 (citable).
Artifacts: `checkpoints/{vae_resisc45_C128_pretrained,resnet18_resisc45_teacher,
joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T2}.pt`,
`results/tier1/resisc45_kd1.0T2/eval_A_resisc45_C128_beta0.01_val.csv`,
runner `scripts/run_resisc45_trial.sh`.

## 15. RESISC45 aux-CE + KD T=4 (2026-09-01) — new winner: 90.8% ∞, 89.5% @ −10 dB

Follow-up to the §14 plateau investigation (errors concentrated in fine-grained
pairs; MSE pretrain discards discriminative detail). Recipe: E5 task-aware
Stage-1 (conv aux head, gamma=0.5 → PSNR 21.3 vs 26.2 plain, but clean-latent
probe already 71.2% val) + joint betashock kd_lambda=1 **T=4**
(`run_resisc45_auxT4.sh`, tag `kd1.0T4auxconv`). Dominates the §14 baseline at
every SNR point:

| SNR (dB) | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ |
|---|---|---|---|---|---|---|---|---|---|---|
| kd1.0T2 (§14)   | 3.4  | 78.6 | 89.3 | 90.0 | 89.7 | 89.9 | 90.0 | 90.0 | 89.96 | 89.96 |
| **kd1.0T4auxconv** | **13.5** | **89.5** | **90.7** | **90.8** | **91.0** | **90.9** | **90.8** | **90.96** | **90.9** | **90.8** |

Findings: (i) +0.9 pp at ∞ (90.8 vs 89.96; ceiling gap 5.1 → 4.3 pp) and
**+10.9 pp at −10 dB** (89.5 vs 78.6 — the −10 dB knee is gone: flat band now
extends −10 → ∞); (ii) KL-rate also dropped (bpp_kl 0.38 vs 0.65) — more
accurate AND more compressed, the IB point moved strictly inward;
(iii) per-class: basketball_court 76.4→82.1, thermal_power 80.7→85.7,
runway/ship/dense_residential leave the worst-10; palace/church stay hard
(teacher itself is 84.4/80.5 there); both-wrong 3.0%. Attribution of the −10 dB
jump is confounded between aux-CE and T=4 (single combined run by design);
a T=4-only ablation would separate them if needed.
Artifacts: `checkpoints/{vae_resisc45_C128_auxconv0.5_pretrained,
joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T4auxconv}.pt`,
`results/tier1/resisc45_kd1.0T4auxconv/eval_A_resisc45_C128_beta0.01_val.csv`,
runner `run_resisc45_auxT4.sh`.

## 16. RESISC45 mixup + RandAugment + SWA (2026-09-01) — winner: 92.4% ∞

Regularization stack on top of §15 (aux-CE ckpt + kd T=4), attacking the
~7 pp train-val gap. New knobs implemented in `joint_vib.py`:
`--mixup_alpha 0.2` (batch-level convex CE mix; KD teacher scores the mixed
image; KL term unchanged by construction) and `--randaugment` (opt-in loader
kwarg, resisc45 only). `--swa` also on (SWA weights 92.29 lost narrowly to
best per-epoch 92.38 — epoch weights kept). Joint-only run
(`scripts/run_resisc45_mixraswa.sh`, tag `kd1.0T4auxconv_mixraswa`), ~5 h.

| SNR (dB) | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ |
|---|---|---|---|---|---|---|---|---|---|---|
| kd1.0T2 (§14)        | 3.4  | 78.6 | 89.3 | 90.0 | 89.7 | 89.9 | 90.0 | 90.0 | 89.96 | 89.96 |
| kd1.0T4auxconv (§15) | 13.5 | 89.5 | 90.7 | 90.8 | 91.0 | 90.9 | 90.8 | 90.96 | 90.9 | 90.8 |
| **+mix/RA/SWA (§16)** | 12.9 | 89.6 | **92.3** | **92.4** | **92.5** | **92.4** | **92.3** | **92.5** | **92.5** | **92.4** |

Findings: (i) +1.6 pp at ∞ over §15 (+2.4 over §14); ceiling gap now
**2.7 pp** (92.4 vs 95.06) — EuroSAT/CIFAR territory; (ii) −10/−20 dB
statistically unchanged vs §15 (the robustness gain was the aux/T4 step; the
regularization stack buys the clean-side accuracy); (iii) flat band −3 → ∞
intact; (iv) landed at the top of the predicted 91.5–92 range. Tests:
`tests/test_mixup_randaugment.py` (loader kwarg + train_epoch mixup path);
suite 70 pass. Artifacts:
`checkpoints/joint_nohead_A_resisc45_C128_beta0.01_conv_se_gap_kd1.0T4auxconv_mixraswa.pt`,
`results/tier1/resisc45_kd1.0T4auxconv_mixraswa/eval_A_resisc45_C128_beta0.01_val.csv`,
runner `scripts/run_resisc45_mixraswa.sh`.

## 17. RadioML 2018.01A trial (2026-09-02) — first non-image modality: 94.2% ∞

1-D IQ pipeline (24-class AMC, frames [2,1024], capture SNR >= +10 dB subset:
3,000/class, 50,400/10,800/10,800 split, unit-power normalized;
`data/prepare_radioml.py` from the DeepSig HDF5 via Kaggle mirror,
CC-BY-NC-SA — cite DeepSig; source deleted after extraction, 564 MB kept).
New: `models/vae1d.py` (6 stride-2 Conv1d stages, latent [C,16] → k=16C
symbols, same accounting as images; linear signed output),
`models/iq_teacher.py` (O'Shea-2018-style 1-D ResNet, 0.38M params),
RF augmentations (phase rotation / circular shift / amp scale; no conjugate
flip — SSB labels), kind="iq" registry branch threaded through
channel/classifier/pretrain/joint/sweep. Full stack: aux-CE Stage-1
(gamma=0.5, clean-latent probe 80.8%) + betashock + kd1.0 **T=4** + RF aug,
C=32 (R=1/4, 512 symbols), bs 128 (bs 256 OOMs the 4050 in pretrain).
Teacher: 100 ep from scratch → **95.20% val** (30 ep was undertrained: 90.1 —
retrained before joint via PAUSE; quality gate in runner).

| SNR (dB) | −20 | −10 | −3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ |
|---|---|---|---|---|---|---|---|---|---|---|
| val acc (%) | 22.9 | 93.0 | 94.0 | 94.1 | 94.0 | 94.1 | 94.1 | 94.2 | 94.2 | **94.2** |

Findings: (i) the signature transfers to a non-image modality untouched —
flat −3 → ∞, graceful −10 dB (−1.2 pp), collapse at −20 (still 5.4x the 4.2%
chance); (ii) ceiling gap **1.0 pp** (94.2 vs 95.2) — the tightest of any
dataset; (iii) channel SNR here stacks on capture SNR (>= +10 dB) — state in
the paper; (iv) predicted 90–94 band: landed at its top. Wall clock: teacher
0.6 h + pretrain 3.1 h + joint 2.8 h + sweep 1 min.
Artifacts: `checkpoints/{resnet18_radioml_teacher (IQResNet — filename is a
contract),vae_radioml_C32_auxconv0.5_pretrained,
joint_nohead_A_radioml_C32_beta0.01_conv_se_gap_kd1.0T4}.pt`,
`results/tier1/radioml_kd1.0T4/eval_A_radioml_C32_beta0.01_val.csv`,
`tests/test_radioml.py` (9 CPU tests; suite 79 pass), runner
`scripts/run_radioml_trial.sh`.

## 18. RadioML rate sweep (2026-09-03) — flat rate–accuracy, monotone robustness

C in {8,16,64} added around the §17 C=32 point (same full-stack recipe:
aux-CE pretrain + betashock + kd1.0T4 + RF aug; shared 95.20% teacher;
`scripts/run_radioml_rate_sweep.sh`, ~6 h/point). Val:

| C | R | k (sym) | −20 | −10 | −3 | 0 | ∞ |
|---|---|---|---|---|---|---|---|
| 8  | 1/16 | 128  | 8.4  | 71.4 | 94.3 | 94.4 | **94.9** |
| 16 | 1/8  | 256  | 19.6 | 87.6 | 92.7 | 93.1 | **93.3** |
| 32 | 1/4  | 512  | 22.9 | 93.0 | 94.0 | 94.1 | **94.2** |
| 64 | 1/2  | 1024 | 42.1 | 92.9 | 93.0 | 93.2 | **93.2** |

Findings: (i) the image-side rate–accuracy signature replicates on RF —
∞-SNR band is flat (93.2–94.9) across an 8× rate range, and the single best
point is the SMALLEST bottleneck: **94.9% from 128 symbols (R=1/16), 0.3 pp
under the clean teacher** — the "transmit spectrum awareness, not spectrum"
number; (ii) deep-noise robustness is monotone in C (−20 dB: 8.4 → 42.1,
C=64 at 10× chance; −10 dB knee gone for C ≥ 32) — the capacity-vs-
robustness trade that feeds (C,K) adaptation now holds on RF; (iii) the
C=16 ∞ point sits ~1–1.6 pp under both neighbors — consistent with
single-seed variance, caveat if plotted. CSVs:
`results/tier1/radioml_kd1.0T4/eval_A_radioml_C{8,16,32,64}_beta0.01_val.csv`.

## 19. RESISC45 rate sweep (2026-09-04) — first non-flat rate–accuracy curve

C in {8, 32} added around the §16 C=128 winner (same winner recipe per point:
aux-CE pretrain + betashock + kd1.0T4 + mixup/RA/SWA; shared 95.06% teacher;
`scripts/run_resisc45_rate_sweep.sh`, ~13 h/point; k = 64C symbols, R = C/768). Val:

| C | R | k (sym) | −20 | −10 | −3 | 0 | ∞ |
|---|---|---|---|---|---|---|---|
| 8   | 1/96 | 512  | 5.5  | 66.4 | 87.7 | 88.4 | **89.1** |
| 32  | 1/24 | 2048 | 4.7  | 71.0 | 90.8 | 91.1 | **91.6** |
| 128 | 1/6  | 8192 | 12.9 | 89.6 | 92.3 | 92.4 | **92.4** |

Findings: (i) **the first dataset where the rate axis visibly bites** —
∞-SNR rises 89.1 → 91.6 → 92.4 (vs flat curves on CIFAR/EuroSAT/RadioML):
45 fine-grained classes need more than ~512 symbols, i.e. RESISC45 is the
non-saturated rate–accuracy curve the paper lacked; (ii) still graceful —
16× rate reduction costs only 3.3 pp at ∞; C=8 pretrain PSNR is 14.3 dB
(reconstruction is essentially destroyed) yet classification holds 89.1,
the sharpest task-vs-fidelity separation measured yet; (iii) robustness
ordering monotone in C as always (−10 dB: 66.4 / 71.0 / 89.6); C=128's
deep-noise advantage is large — extend snrext floors before drawing (C,K)
policies at low C here. CSVs:
`results/tier1/resisc45_kd1.0T4auxconv_mixraswa/eval_A_resisc45_C{8,32,128}_beta0.01_val.csv`.
Extend later with `C_LIST="4 16 64" ./run_resisc45_rate_sweep.sh`.

## 19b. RESISC45 rate sweep completed (2026-09-07) — full six-point curve

C in {4, 16, 64} added (`C_LIST="4 16 64" scripts/run_resisc45_rate_sweep.sh`,
winner recipe per point, shared teacher). Combined with §16/§19, val:

| C | R | k (sym) | −20 | −10 | −3 | 0 | ∞ |
|---|---|---|---|---|---|---|---|
| 4   | 1/192 | 256  | 2.6  | 57.1 | 80.9 | 82.4 | **83.8** |
| 8   | 1/96  | 512  | 5.5  | 66.4 | 87.7 | 88.4 | **89.1** |
| 16  | 1/48  | 1024 | 4.6  | 62.7 | 89.6 | 89.9 | **89.9** |
| 32  | 1/24  | 2048 | 4.7  | 71.0 | 90.8 | 91.1 | **91.6** |
| 64  | 1/12  | 4096 | 11.5 | 86.2 | 91.3 | 91.5 | **91.8** |
| 128 | 1/6   | 8192 | 12.9 | 89.6 | 92.3 | 92.4 | **92.4** |

Findings: (i) ∞-SNR curve is monotone 83.8 → 92.4 with the knee at C≈8:
below 512 symbols accuracy falls ~5 pp per halving; above it, ~1 pp per
doubling — the campaign's only non-saturated rate–accuracy curve; (ii) at
C=8 the equivalent 0.036 bpp (10 dB capacity) is below a JPEG header — the
task latent operates where reconstruction-first is infeasible (separation-
baseline argument); (iii) deep-noise robustness splits into two regimes:
C ≤ 32 collapse at −20 (recipe trains U(−10,20)); C ≥ 64 hold 86–90% at
−10 — snrext floors are the lever if low-C deep-noise points are needed.
CSVs: `results/tier1/resisc45_kd1.0T4auxconv_mixraswa/`.

## 20. RadioML System B (2026-09-07) — reconstruction is a wasteful intermediary (except in deep noise)

First non-image System B: decode(z_noisy) -> waveform -> IQResNet classifier,
same aux-CE C=32 pretrain + betashock + kd1.0T4 + RF aug as the §17 System A
run (`run_radioml_systemB.sh`, lam=1.0, ~13.5 h incl. queue wait; smoke-gated
launch via chain script). Val, vs System A at the identical operating point:

| SNR (dB) | −20 | −10 | −3 | 0 | 5 | 10 | 20 | ∞ |
|---|---|---|---|---|---|---|---|---|
| System A (§17) | 22.9 | **93.0** | **94.0** | **94.1** | **94.1** | **94.2** | **94.2** | **94.2** |
| System B (§20) | **36.7** | 87.6 | 88.8 | 88.6 | 88.8 | 88.9 | 88.9 | 89.2 |

Findings: (i) System A dominates the whole operational band (−10 dB → ∞) by
5.0–5.4 pp — forcing waveform reconstruction before classification discards
task information the latent classifier keeps: the task-oriented thesis as a
measurement, on RF; (ii) System B wins at −20 dB (36.7 vs 22.9) — the decoder
acts as a denoiser in deep noise, mirroring the CIFAR campaign's low-SNR
System B behavior; a (system, C, K) policy could even exploit this;
(iii) PSNR/SSIM are NaN by design (image-only metrics; iq guard in
snr_sweep). Artifacts:
`checkpoints/joint_nohead_B_radioml_C32_beta0.01_lam1.0_kd1.0T4.pt`,
`results/tier1/radioml_systemB_kd1.0T4/eval_B_radioml_C32_beta0.01_lam1.0_val.csv`,
runner `run_radioml_systemB.sh`, test `test_system_b_end_to_end_1d`.

## 20b. §20 interpretation RETRACTED — RadioML System B collapsed (2026-09-07)

Diagnosis probes (CPU, 4,096-frame val subset, ∞ SNR) on the §20 checkpoint:
teacher-on-clean 94.95%; **B-classifier-on-x_hat 88.2%; teacher-on-x_hat
3.96% (chance); B-classifier-on-clean-x 3.86% (chance); recon MSE 1.0001;
x_hat power 1.9e-4 (vs 1.0 input); corr(x, x_hat) = −0.004.**

Conclusion: joint training abandoned reconstruction entirely — the decoder
outputs a near-zero private code (not a waveform) and the classifier decodes
that code; neither can process the other's "real" domain. Mechanism: CE+KD
gradients flow THROUGH the decoder and overwhelmed the unweighted lam=1 MSE
term, and the linear IQ output head (no Sigmoid anchor, unlike the image
decoder) let the output scale collapse. The §20 numbers are therefore a
handicapped latent classifier, NOT reconstruct-then-classify; the
"decoder-as-denoiser at −20 dB" reading is retracted. Do not present §20 as
a System B result.

Fix options for a genuine rerun (untested): (a) drop KD from System B
(CIFAR-B parity — CIFAR B never used KD and did not collapse); (b) weight
recon up (lam≈10 puts the MSE term at CE scale); (c) freeze the decoder at
its pretrained weights during joint — guarantees the reconstruct-then-
classify semantics by construction. RESISC45 System B (running, launched
22:38 with KD) carries the same risk — monitor early val PSNR; its Sigmoid
output + image-scale MSE may protect it, as on CIFAR.

**§20b correction (2026-09-08):** KD is implemented ONLY in the System A
branch of `joint_vib.py` — the `--kd_lambda 1.0` passed to both System B
runners was silently ignored (epoch logs show kd=0.0000). The RadioML
collapse therefore occurred under pure CE through the decoder; the
no-output-anchor mechanism stands, the KD attribution does not. RESISC45
System B (running): recon degraded but stable (PSNR ~15 dB vs 26.2 pretrain,
Sigmoid-anchored) — legibility probe (teacher on x_hat) required at
completion before quoting it.

## 21. RESISC45 System B + the legibility audit (2026-09-08)

RESISC45 System B (C=128, plain §14 pretrain, ImageNet ResNet-18 clf,
lam=1.0, no KD — see §20b correction; `run_resisc45_systemB.sh`): best val
**87.0%**, sweep −20: 15.1, −10: 78.4, −3: 86.0, ∞: **86.9** (System A
winner: 12.9 / 89.6 / 92.3 / 92.4). PSNR stable ~15.6 dB (pretrain: 26.2).

**Legibility probes** (frozen teacher on x_hat at ∞; B clf on clean x;
~1k-sample val subsets):

| Model | teacher on x_hat | B clf on clean | verdict |
|---|---|---|---|
| RadioML B (§20)  | 4.0% (chance) | 3.9% (chance) | total collapse (§20b) |
| RESISC45 B (§21) | 2.4% (chance) | 4.6% (~chance) | **code hidden in plausible-looking images** — Sigmoid prevented amplitude collapse, PSNR 15.6 was a false health signal |
| CIFAR B randclf C=128 (legacy campaign) | 42.1% | 18.4% | partially legible — real class structure in recons, but most accuracy flows through co-adapted features |

Finding: jointly-trained reconstruct-then-classify systems drift toward
latent-code communication through the decoder; severity varies (CIFAR
partial, RESISC45/RadioML total). Existing System B numbers are valid as
"jointly trained B" but must NOT be described as classification of faithful
reconstructions; paper framing needs this caveat (incl. the legacy CIFAR B
table). The honest reconstruct-then-classify baseline requires constraining
the recon path — the §20b fix run (frozen decoder) tests this on RadioML;
if encoder-side collusion through the fixed decoder still appears in the
probes, fall back to full-freeze (VAE frozen, classifier-only training).
Probes: scratchpad diagnose scripts; CSV:
`results/tier1/resisc45_systemB_kd1.0T4/eval_B_resisc45_C128_beta0.01_lam1.0_val.csv`.

## 22. RadioML System B fixed rerun — frozen decoder (2026-09-08)

C=32 only (per §20b fix plan): `--freeze_decoder` (decoder pinned at aux
pretrain weights, excluded from optimizer — new flag), no KD (§20b: KD was
never active in B anyway), clf lr corrected 1e-5 → 1e-3 for the from-scratch
IQResNet. Tag `frzdec`, `run_radioml_systemB_fix.sh`.

Sweep (val): −20: 10.2, −10: 52.0, −3: 85.0, 0: 87.2, ∞: **88.3**.
Probes (4,096-frame subset): teacher on x_hat **39.4%** (was 4.0 collapsed),
B clf on clean x 27.7%, recon MSE **0.133** (pretrain 0.056; collapsed 1.00).

Findings: (i) freezing the decoder prevents the total §20b collapse —
reconstructions carry real, independently-legible signal; (ii) partial
encoder-side collusion remains: the trainable encoder drifted latents
(MSE 0.056 → 0.133) so part of the accuracy still flows through co-adapted
patterns — same partial regime as legacy CIFAR B (39% vs 42% legibility);
(iii) the honest B is far noise-fragile vs the collapsed code (−10 dB: 52.0
vs 87.6) — genuine waveform reconstruction degrades fast in noise, further
evidence for classify-the-latent; (iv) the bulletproof baseline remains
full-freeze (VAE frozen, classifier-only) if a collusion-free number is
needed. A-vs-B (honest): 94.2 vs 88.3 at ∞ (−5.9 pp), 93.0 vs 52.0 at
−10 dB (−41 pp). Artifacts:
`checkpoints/joint_nohead_B_radioml_C32_beta0.01_lam1.0_frzdec.pt`,
`results/tier1/radioml_systemB_frzdec/eval_B_radioml_C32_beta0.01_lam1.0_val.csv`.

## 23. EuroSAT System B, frozen decoder (2026-09-09) — B matrix job 1

C=128, plain pretrain, frzdec, no KD (`run_systemB_matrix.sh` job 1; sweep
run separately on CPU). Val: −20: 23.3, −10: 80.3, −3: 94.6, 0: 95.0,
∞: **95.2** (System A winner: 95.0 / 96.8 / 96.9 / 97.0 / 97.1).
Probes: recon MSE 0.009, teacher-on-x_hat 32.8% (teacher blur-brittleness;
frozen decoder precludes decoder-side code), B-clf-on-clean 65.4%.
Findings: (i) mildest honest A−B gap of the campaign (1.9 pp at ∞) —
consistent with coarse-task/roomy-latent; (ii) PSNR tracks channel SNR
(16.4 → 20.7 dB), the signature of genuine reconstruction; (iii) noise gap
is decisive: A 95.0 vs B 23.3 at −20 dB. A−B gap ordering across datasets:
EuroSAT 1.9 < RESISC45 ~5.5 < RadioML 5.9 — reconstruction's cost scales
with task granularity. CSV:
`results/tier1/eurosat_systemB_frzdec/eval_B_eurosat_C128_beta0.01_lam1.0_val.csv`.

## 24. RESISC45 System B frozen-decoder rerun (2026-09-09) — B matrix job 2

Honest rerun of the co-adapted §21 run (plain pretrain, frzdec, no KD, same
augment set). Best val **87.5%** at ∞ — 0.6 pp ABOVE the co-adapted 86.9,
i.e. the private code bought nothing on RESISC45. Probes: recon MSE 0.008,
teacher-on-x_hat 40.0% (vs 2.4% co-adapted — legible now), B-clf-on-clean
58.7% (vs 4.6%). Honest A−B gap at ∞: 92.4 − 87.5 = **4.9 pp**.
Updated gap ordering: EuroSAT 1.9 < RESISC45 4.9 < RadioML 5.9.
Ckpt: `joint_nohead_B_resisc45_C128_beta0.01_lam1.0_frzdec.pt`.

## 25. System B improvement matrix complete (2026-09-10) — the fidelity-accuracy frontier

RadioML levers vs the frzdec baseline (88.3, §22), all C=32, joint-only:
KD-in-B (newly wired) **88.3** (no change); teacher head-init **86.7**
(negative transfer: clean-waveform features adapt worse than learning
recon-native ones); lam=10 trainable decoder **86.6** with the BEST recon of
any B (teacher-on-x_hat 56.3%, MSE 0.0105 < pretrain 0.056).

Headline finding — across the B family, accuracy and reconstruction
legibility anti-correlate: 89.2 (illegible code) > 88.3 (partial, frzdec) >
86.6 (most legible, lam10). The latent's fixed budget is reallocated between
fidelity and task information; no reconstruct-then-classify configuration
approaches System A (94.2). Classifier-side levers (KD, head-init) do
nothing/harm — the ceiling is set by what survives reconstruction.
EuroSAT/RESISC45 honest baselines: §23/§24. Ckpts:
`joint_nohead_B_radioml_C32_beta0.01_lam1.0_frzdec_{kd,headinit}.pt` (note:
headinit ckpt prefix is joint_B_), `joint_nohead_B_radioml_C32_beta0.01_lam10.0_lam10.pt`.

## 26. RadioML scratch series (2026-09-10) — the gap is intrinsic

End-to-end from random init (--no_pretrain), no KD, C=32, joint-only:

| Run | Train SNR | Val acc (inf) | teacher-on-x_hat | recon MSE |
|---|---|---|---|---|
| scratch B, noisy | U(−10,20) | 80.1 | 28.4% | 0.156 |
| scratch A, inf   | 100 dB    | **91.9** | — | — |
| scratch B, inf   | 100 dB    | 74.6 | 25.5% | 0.226 |

References: two-stage A 94.2 (noise-trained); two-stage frzdec B 88.3.

Findings: (i) **A beats B by 17.3 pp from scratch on a PERFECT channel**
(91.9 vs 74.6, identical training) — the reconstruction penalty is intrinsic
to the objective, not an artifact of noise or warm-starting; (ii) scratch B
did not fully collapse (recon improves fastest from random init, so a
recon-ish decoder forms before CE dominates) but is strictly worse than
two-stage B on both axes (80.1/28% vs 88.3/39%) — two-stage pretraining is
worth +8.2 pp for B; (iii) scratch-inf A 91.9 < two-stage noise-trained A
94.2 — the pretrain+aux+KD recipe wins even with no channel to fight;
(iv) oddity: scratch B trained WITH noise beats scratch B trained clean
(80.1 vs 74.6) — channel noise acts as regularization for the joint recon
path. Ckpts: `nopretrain_{A,B}_radioml_C32_*_scratch{,inf}.pt`.

**§26b — scratch-checkpoint SNR sweeps (2026-09-11):** scratchinf_A holds a
surprising flat band (−3: 90.7 → ∞: 91.9) despite clean-only training — the
VIB latent + L2 power norm confer innate partial robustness; scratchinf_B
collapses below +10 dB (−3: 44.2, −10: 18.8); scratch_B(noisy) −3: 78.2,
−10: 59.5. CSVs: `results/tier1/radioml_scratch{inf_A,inf_B,_B}/`.
Missing attribution cell scratch-A-noisy queued (`run_radioml_scratchA_noisy.sh`).

## 27. Scratch-A-noisy (2026-09-11) — System A attribution 2x2 complete

End-to-end System A, random init, snr U(−10,20) (JFS analog on RF), C=32:
−20: 26.6, −10: 91.2, −3: 92.2, ∞: **92.5**. Full System A 2x2 (∞ / −10):
two-stage+noisy 94.2/93.0 | scratch+noisy 92.5/91.2 | scratch+clean
91.9/60.6. Attribution: two-stage pretraining +1.7 pp at ∞ over scratch
(both noisy); noise-aware training +30.6 pp at −10 dB for scratch (+0.6 at
∞ — costs nothing clean, saves everything noisy). Ckpt:
`nopretrain_A_radioml_C32_beta0.01_conv_se_gap_scratchnoisy.pt`;
CSV `results/tier1/radioml_scratchnoisy_A/`.

**§24b — RESISC45 B frzdec sweep (2026-09-11):** −20: 4.8, −10: 42.2,
−3: 84.3, 0: 86.4, ∞: 87.6. A−B at −10 dB: −47.4 pp — honest reconstruction
is noise-fragile on images exactly as on RF (§22). A-vs-B table now uniform
for RESISC45. CSV: `results/tier1/resisc45_systemB_frzdec/`.

## 28. snrext20 floors for the new datasets (2026-09-12)

RESISC45 C=128 winner recipe + snr U(−20,20)
(`scripts/run_snrext_floors.sh`, tag kd1.0T4auxconv_mixraswa_snrext20): −20: **37.5**
(was 12.9, 2.9x, 17x chance), −10: **91.4** (+1.8), −3: 91.8, ∞: 91.8
(−0.6 vs winner). Cliff removed; 45-class deep noise remains intrinsically
harder than CIFAR/EuroSAT (87.5/95.0 at −20). RadioML C=32 + snrext20:
pending (next in chain).

**§28b — RadioML C=32 snrext20 (2026-09-12):** −20: **47.1** (was 22.9, 2.1x),
−10: 92.9, −3: 94.6, ∞: **94.4** (+0.2) — strict domination, new RadioML
champion (`kd1.0T4_snrext20`); teacher gap now 0.8 pp. Unlike RESISC45 the
floor cost nothing at the ceiling.

## 29. RESISC45 scratch-inf (2026-09-12) — two-stage trend completes

End-to-end System A, random init, snr fixed 100 dB, C=128: best val **88.0**
(two-stage winner 92.4 → two-stage +4.4 pp). Scratch-vs-two-stage trend at
∞ across datasets: CIFAR ≈ tie (90.0 vs 89.9) < RadioML +2.3 (91.9 vs 94.2)
< RESISC45 +4.4 (88.0 vs 92.4) — the pretrained prior matters more as the
task gets finer-grained. Ckpt:
`nopretrain_A_resisc45_C128_beta0.01_conv_se_gap_scratchinf.pt`.

## 30. Test-split confirmation (2026-09-14) — final_test populated

All champion checkpoints swept on the held-out TEST split
(`scripts/run_final_test_sweeps.sh` → `results/final_test/`). System A test vs val
at ∞: EuroSAT 96.7/97.0, RadioML 94.2/94.4, RESISC45 92.0/92.4 (ext 91.3/91.8),
CIFAR combo 88.8/89.4 (ceiling 88.9/89.9), ImageNette 84.9/83.7 (test HIGHER);
−20 dB: CIFAR 86.7/87.5, EuroSAT 94.9/95.0, RESISC45ext 37.8/37.5, RadioML
46.0/47.1. Honest System B: EuroSAT 95.2/95.2, RadioML 87.9/88.3, RESISC45
85.3/87.6 (largest deviation, −2.3 pp). Conclusion: no val overfitting of
consequence; A within 1.2 pp everywhere.

## 31. Separation baseline (2026-09-14) — reviewers' efficacy proof

`eval/separation_baseline.py`: JPEG/WebP quality ladder scored by the frozen
teacher + capacity-achieving transmission (B bits → B/log2(1+γ) symbols;
idealized IN THE BASELINE'S FAVOR). Symbols to match the champion's accuracy
(WebP, best codec):

| Match | 20 dB | 10 | 0 | −10 | −20 | ours |
|---|---|---|---|---|---|---|
| EuroSAT ≥97%  | 1.8k | 3.4k | 11.7k | 85k  | 818k  | **2048** |
| RESISC45 ≥92% | 2.9k | 5.6k | 19.3k | 140k | 1.34M | **8192** |

Findings: (i) clean asymmetry — digital competitive at 20 dB (separation
theory), 5–6x worse at 0 dB, 17–42x at −10, 164–400x at −20; (ii) iso-budget
at 0 dB (2048 sym EuroSAT): 97.1 vs 52.7%; (iii) low-rate infeasibility: the
64-symbol C=4 budget at 20 dB carries 426 bits < the smallest legal WebP
bitstream (528 bits) — reconstruction-first is inexpressible there;
(iv) practical MODCODs floor at −10 dB (DVB-S2X), making sub-−10 comparisons
moot for the digital chain. CSVs: `results/separation/`. Now §IX-D of
main_v2.tex.

## 32. Lossless-compression baseline (2026-09-16)

WebP-lossless / PNG over 2,048 val images (scratchpad lossless_rate.py),
capacity-achieving transmission as in §31. Lossless delivery = bit-exact =
clean-ceiling accuracy (98.4/95.1), i.e. +1.3/+2.7 pp over our champions —
at a cost: WebP-ll avg 37.9 kbits (EuroSAT) / 151.7 kbits (RESISC45) →
symbol multiples vs ours (2048/8192): 2.8x @20 dB, 5.4x @10, 18.5x @0,
135x @−10, ~1,290x @−20. Rate saved by the task latent: 64% @20 dB,
94.6% @0, >99.2% below −10. PNG ~35% worse than WebP-ll throughout.
RadioML analytic: 16-bit IQ = 32,768 bits/frame (noise-like, ~incompressible
losslessly) → ~10x our 512-sym champion @20 dB, ~460x @−10.

## 33. Practical separated-stack simulation (2026-09-16)

`eval/practical_separation.py`: adaptive WebP source coding + DVB-S2X ACM
(MODCOD threshold model per EN 302 307-1/-2, VL-SNR floor −9.9 dB Es/N0;
per-image best-fit quality; undelivered images score chance). MATCHED symbol
budgets vs System A champions, 1,024 val images:

| SNR (dB) | −20 | −10 | −3 | 0 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|---|---|
| EuroSAT ours (2048 sym)      | 95.0 | 96.9 | 97.0 | 97.1 | 97.0 | 97.0 | 97.1 | 97.1 |
| EuroSAT practical (2048)     | 10.0 | 10.0 | 10.0 | 17.6 | 24.5 | 37.7 | 64.1 | 84.4 |
| EuroSAT practical (4x, 8192) | 10.0 | 10.0 | 30.2 | 68.4 | 77.9 | 84.5 | 94.8 | 97.8 |
| RESISC45 ours (8192 sym)     | 37.5 | 91.4 | 92.3 | 92.4 | 92.4 | 92.3 | 92.5 | 92.5 |
| RESISC45 practical (8192)    | 2.2  | 2.2  | 3.9  | 20.6 | 38.5 | 50.4 | 79.1 | 92.9 |

Findings: (i) at matched budget the deployed-architecture stack NEVER matches
the task-oriented system on EuroSAT at any SNR (84.4 vs 97.1 even at +20 dB —
256APSK 3/4 affords only ~6 kbits → WebP q85); RESISC45 reaches parity only
at +20 dB; (ii) below −3 dB the stack delivers nothing (no MODCOD closes /
no legal bitstream fits) where ours holds 91-97%; (iii) even 4x the symbol
budget leaves the stack behind everywhere at/below +10 dB (68.4 vs 97.1 at
0 dB) — it overtakes only at +20 dB with 4x resources; (iv) failure modes
split: SNR-side (MODCOD floor) and rate-side (bit budget forces q=1 or
non-delivery). Complements §31 (capacity bound) with the practical ACM
answer. CSVs: results/separation/*_practical_b*.csv. Not yet in the paper
(per user instruction, no paper edits without explicit request).

## 34. Capacity-accounting correction for the separation baselines (2026-09-18)

User-flagged inconsistency: §III of the paper counts REAL channel uses, but
`eval/separation_baseline.py` charged the idealized digital chain
log2(1+γ) bits per REAL symbol — that is the COMPLEX-channel capacity, a 2x
overcredit to the baseline. Consistent convention (now in the code): k
unit-power real coefficients pair into k/2 complex symbols whose Es/N0 equals
the per-real-symbol γ numerically, so the chain moves 0.5·log2(1+γ) bits per
real use; k_digital = 2B/log2(1+γ). `eval/practical_separation.py` (§33) was
already consistent ((k/2)·η, η per complex symbol) — Table VI unchanged.

Corrected §31 table (real symbols to match champion accuracy; bits and
accuracies unchanged, conversion doubled):

| Match | 20 dB | 10 | 0 | −10 | −20 | ours |
|---|---|---|---|---|---|---|
| EuroSAT ≥97%  | 3.5k | 6.8k | 23.5k | 171k | 1.64M | **2048** |
| RESISC45 ≥92% | 5.8k | 11.1k | 38.5k | 280k | 2.69M | **8192** |

Ratios: 4.7–11.5x at 0 dB, 34–83x at −10, 328–799x at −20. At +20 dB the
claim splits: chain still cheaper on RESISC45 (0.7x) but now 1.7x ours on
EuroSAT. 64-symbol example: 20 dB link carries 213 bits (was 426), still <
528-bit smallest WebP stream. §32 lossless multiples double likewise:
WebP-ll 5.6x @20 dB … ~2,580x @−20; RadioML analytic ~19x @20, ~930x @−10.
Paper (main_v3.tex) Table V, §VII-A sentences, and abstract ratios updated;
correction favors the task-oriented system everywhere except the EuroSAT
+20 dB point, where it flips against the baseline.

## 35. Idealized digital baseline at matched budget (2026-10-27)

`eval/practical_separation.py --channel capacity` (new flag; default
`dvbs2x` unchanged): same per-image adaptive WebP source coder as §33, but
the bit budget is the real-AWGN capacity (k/2)·log2(1+γ) instead of a
DVB-S2X MODCOD's (k/2)·η. 1,024 val images; undelivered images score chance.
Replaces the §33 table in the paper (main_v5.tex Table `tab:digital`): one
digital baseline, the one that upper-bounds every practical code.

| SNR (dB) | −20 | −10 | −3 | 0 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|---|
| EuroSAT digital (2048) | 10.0 | 10.0 | 16.0 | 19.0 | 54.3 | 70.5 | 87.3 |
| EuroSAT digital (8192) | 10.0 | 12.5 | 60.8 | 73.6 | 91.9 | 96.8 | 97.8 |
| RESISC45 digital (8192) | 2.2 | 2.2 | 9.4 | 30.4 | 68.8 | 86.7 | 93.5 |

Findings: (i) at matched budget the capacity-charged chain is below the
latent model at every SNR on EuroSAT (87.3 vs 97.1 at +20 dB; 19.0 vs 97.1
at 0 dB, only 53% of images deliverable); (ii) RESISC45 parity only at
+20 dB (93.5 vs 92.5), 30.4 vs 92.4 at 0 dB; (iii) nothing delivered at
−10 dB on either dataset vs >90% for the E20 latent models; (iv) 4x the
EuroSAT budget reaches parity at +10 dB and above. Same picture as the
DVB-S2X stack (§33), slightly kinder to digital at mid-SNR as expected.
CSVs: `results/separation/*_capacity_b*.csv`; log
`results/logs/capacity_baseline.log`.

## 36. EuroSAT end-to-end (scratch-noisy) A, C=128 (2026-10-27)

`scripts/run_scratch_noisy_queue.sh` job 1: random init, U(−10,20), no KD, C=128,
150 ep, same recipe as the RadioML scratch-noisy run (§27). Best val
**96.9%**; sweep −20: 88.8, −10: 96.9, −3: 96.9, 0: 96.7, ∞: 96.9.
Two-stage champion: 97.1 / 96.9 (∞ / −10) → pretraining margin **+0.2%**
at ∞, 0.0 at −10 dB (CIFAR-like tie; RadioML +1.7, RESISC45 +4.4). Note the
scratch model's −20 dB (88.8) is below the two-stage E20 champion (95.0) but
the scratch run trained with a −10 floor, so not a matched comparison.
Fills the EuroSAT end-to-end cell of the paper's receiver table.
CSV `results/tier1/eurosat_scratchnoisy_A/eval_A_eurosat_C128_beta0.01_val.csv`;
ckpt `nopretrain_A_eurosat_C128_beta0.01_conv_se_gap_scratchnoisy.pt`.
RESISC45 job 2 running.

## 37. RESISC45 end-to-end (scratch-noisy) A, C=128 (2026-10-28)
`scripts/run_scratch_noisy_queue.sh` job 2: `--no_pretrain`, U(−10,20), no KD,
150 epochs, bs 32, tag `scratchnoisy`. Best val **89.2%**. Sweep (val %):
−20: 7.1 | −10: 80.4 | −3: 88.6 | 0: 89.1 | 5: 89.0 | 10: 89.2 | 20: 89.2 | ∞: 89.2.
Replaces the scratch-inf 88.0 (§29) in the paper's receiver table so all
three end-to-end entries are trained under noise. Two-stage (92.4 / 89.6)
leads by 3.2% noise-free and 9.2% at −10 dB. Pretraining margins, noise-free /
−10 dB: EuroSAT 0.2 / 0.0, RadioML 1.7 / 1.8, RESISC45 3.2 / 9.2.
CSV `results/tier1/resisc45_scratchnoisy_A/eval_A_resisc45_C128_beta0.01_val.csv`;
ckpt `nopretrain_A_resisc45_C128_beta0.01_conv_se_gap_scratchnoisy.pt`.
β-shock controls (`scripts/run_betashock_controls.sh`) relaunched 2026-10-28 after the
wait loop matched its own launcher; EuroSAT then RadioML in progress.

## 38. β-shock controls (2026-10-28) — EuroSAT: no effect
`scripts/run_betashock_controls.sh`: champion recipes with constant β=0.01 from
epoch 1 (no `--beta_warmup`). EuroSAT C=128 kd1.0T2_noshock: best val
**97.1%**; sweep −20: 67.3 | −10: 96.9 | −3: 97.0 | 0: 96.8 | 10: 97.0 | ∞: 97.0.
Champion with β-shock: 97.1 / 96.9 (∞ / −10). The schedule is not needed on
EuroSAT; the CIFAR-10 result (68.5 → 89.3) does not transfer. RadioML C=32
kd1.0T4_noshock running. CSV `results/tier1/eurosat_kd1.0T2_noshock/`.
RadioML C=32 kd1.0T4_noshock (2026-10-28): best val **94.2%**; sweep −20: 21.3 |
−10: 93.2 | −3: 94.0 | 0: 94.1 | 10: 94.2 | ∞: 94.2. Champion with β-shock:
94.2 / 93.0 / 22.9 (∞ / −10 / −20). No effect on RadioML either. Conclusion:
the β-shock schedule is not a contributor on the paper's datasets; the
CIFAR-10 68.5 → 89.3 result is CIFAR-specific. CSV
`results/tier1/radioml_kd1.0T4_noshock/`.

## §39 — Test-split evaluation of every paper model (2026-10-29)

Mentor comment: Tables I–III reported validation accuracy and the LEO policy
is calibrated on validation curves. `scripts/run_test_split_eval.sh` re-ran every
model that appears in main_v5.tex on the **test** split (no retraining;
selection and the $A_C$ curves stay on val). Outputs: `results/final_test/<tag>/`
(no `_val` suffix), `results/separation/*_capacity_b*_test.csv`,
`results/leo_pass/leo_pass_B512_z-8.0dB_test.csv`, `results/plots/fig_leo_pass_demo_test.{png,pdf}`.
`eval/practical_separation.py` gained `--split`.

Val → test, selected (∞ / −10 / −20):
- EuroSAT C128 base: 97.1/96.9/77.3 → 97.2/97.0/77.9; E20: 97.0/96.9/95.0 → 96.7/96.6/94.7
- RESISC45 C128 base: 92.4/89.6/12.9 → 92.0/88.8/12.7; E20: 91.8/91.4/37.5 → 91.3/90.9/37.4
- RadioML C32 base: 94.2/93.0/22.9 → 94.1/92.9/23.4; E20: 94.4/92.9/47.1 → 94.2/92.9/47.0; C8: 94.9/71.4/8.4 → 94.7/70.0/8.5
- Scratch-noisy (∞/−10): EuroSAT 96.9/96.9 → 96.7/96.8; RESISC45 89.2/80.4 → 88.3/79.3; RadioML 92.5/91.2 → 92.4/91.3
- System B frzdec (∞/−10): EuroSAT 95.2/80.3 → 95.2/81.8; RESISC45 87.6/42.2 → 85.3/41.1; RadioML 88.3/52.0 → 87.9/52.9
- RadioML scratch-inf (∞/−10): 91.9/60.6 → 92.0/61.1 (noise-aware training adds +0.4 at ∞, +30.2 at −10 on test)
- EuroSAT MRC at −20 dB (snrext15 ckpts): C4×16 86.5 → 87.4; C16×4 86.8 → 87.3; C64×1 (E20) 87.7 → 87.3
- Capacity digital, EuroSAT 2048 at 0/20 dB: 19.0/87.3 → 18.0/87.9; 8192: 73.6/97.8 → 72.6/97.8; RESISC45 8192: 30.4/93.5 → 29.3/92.5
- LEO B=512: joint 93.1 mean / 77.7 min → 93.3 / 80.1; widest-fit 92.6/73.0 → 92.6/74.2; fixed C=8 66.9 → 66.4. Same (C,K) choices.
- Teacher test acc (from training logs): EuroSAT 98.3, RESISC45 94.7, RadioML 95.2.

All shifts ≤1.5% except RESISC45 System B at ∞ (−2.3) and the LEO minimum
(+2.4). No conclusion in the paper changes sign. Paper proposal: tmp.md #45.


## §40 — Digital baseline over the LEO pass (2026-11-13)

Question: the 216×/2,200× budget factors in VI-B were a bit-accounting
calculation on the validation WebP ladder, not a run. `runtime/leo_demo.py`
gained `--digital [--digital_channel capacity|dvbs2x]`: every image of the
split is WebP-encoded once at the quality ladder of
`eval/practical_separation.py`; at each pass step the capacity bit budget
`0.5·B·log2(1+γ)` is applied per image, the best-fitting encoding is decoded
and classified by the clean-input teacher, and undelivered images score
chance. Unit tests in `tests/test_leo_pass.py`.

Run (test split, EuroSAT, B=512, zenith −8 dB; ~2 min):
`results/leo_pass/leo_pass_B512_z-8.0dB_test_digital.csv`,
`results/plots/fig_leo_pass_demo_test_digital.{png,pdf}`,
log `results/logs/leo_pass_test_digital.log`. Joint-policy and widest-fit
columns are identical to the paper CSV (same seeds).

- Bit budget per image over the pass: 5.3 bits (horizon, −18.4 dB) to 54.2
  bits (zenith, −8 dB). Smallest WebP stream on the test split: 528 bits.
- Delivered fraction 0.0% at every step → digital accuracy 10.0% (chance)
  for the whole pass, against 93.3% mean / 80.1% minimum for the joint policy.
- WebP q=95 (the 97% quality point) averages 11,787 bits/image on test
  (11,744 on val). Budget multiple needed to carry it: 218× at zenith,
  2,209× at the horizon (paper says 216× / 2,200× from the val ladder).
  Proposal: tmp.md #53 (216 → 218; 2,200 unchanged).
- DVB-S2X variant not run: its VL-SNR floor is −9.9 dB, above the whole
  pass, so no MODCOD closes at any step (0 bits by construction).
