# Information Bottleneck in Task-Oriented Communications

Researcher: Srihari Kompella

A research codebase for **task-oriented communication** under the
**Information Bottleneck (IB)**. An encoder compresses an image or an RF
capture into a compact latent, the latent crosses a noisy (AWGN) channel, and
the receiver classifies directly from the noisy latent (System A) or
reconstructs first and then classifies (System B). Training uses the
**Variational Information Bottleneck (VIB)** objective, so the loss optimizes
the rate–accuracy trade-off directly.

Two contributions are built here:

1. **Two-stage training.** Pretrain the compressor on reconstruction, then
   jointly fine-tune encoder and task head through the channel under the VIB
   loss with per-batch SNR sampling. One model per latent width covers the
   whole SNR band without a cliff.
2. **A link-adaptive transmitter.** A library of trained widths plus a runtime
   policy that picks the latent width `C` and the repetition count `K` for the
   current SNR and channel-use budget, with maximum-ratio combining at the
   receiver. No retraining when the link changes.

The paper is included as [`main_v6.pdf`](main_v6.pdf) (6 pages, IEEE
conference format). It reports results on three public datasets: EuroSAT, NWPU-RESISC45,
and RadioML 2018.01A. CIFAR-10 and ImageNette were the development datasets
and are still supported; MSTAR has loaders but no trained models.

---

## Pipeline

```
Input X  (image [3,H,W] or IQ frame [2,1024])
   |
   v
[VAE encoder] -> (mu, logvar) -> reparameterize -> Z   [B, C, Hz, Wz]  (or [B, C, 16] for IQ)
   |
   v
[L2 power normalization]        (average power constraint, not tanh)
   |
   v
[AWGN channel] x K repetitions  (non-trainable, differentiable; MRC-averaged at the receiver)
   |
   v
Z_noisy
   |
   +--> [VAE decoder]     -> X_hat -> classifier   (System B)
   |
   +--> [classifier head] -> Y_hat                 (System A)
```

- **System A — direct classifier:** classify the noisy latent with the
  `conv_se_gap` head (Conv 1x1 + BN + ReLU + Squeeze-Excite + GAP + MLP). The
  head is `C`-dependent, so each width is its own checkpoint.
- **System B — reconstruct-then-classify:** decode the noisy latent, then
  classify the reconstruction with a ResNet-18. The paper's System B keeps the
  Stage-1 decoder frozen (`--freeze_decoder`, tag `frzdec`).

Channel model: per-sample L2 power normalization
`z_norm = z / sqrt(mean(z^2) + 1e-8)`, noise std `1 / sqrt(10^(rho/10))` for
SNR `rho` in dB, with `rho = inf` a perfect channel. During training the SNR
is sampled per batch from `Uniform(rho_min, rho_max)`; the default range is
`[-10, 20]` dB and the extended-floor variants use `-15` (`snrext15`) or
`-20` dB (`snrext20`, "E20" in the paper).

Channel cost: a width-`C` latent occupies `k(C) = C * Hz * Wz` real channel
uses, so `16C` for 64x64 images and for RF captures, `64C` for 128x128 images.
Sending it `K` times costs `k(C) * K`.

---

## Datasets

All loaders share one interface, `get_loaders(name) -> (train, val, test)`,
dispatched through `data/registry.py`. Adding a dataset is one `DATASET_META`
entry plus one loader function.

| Name | Input | Classes | Latent | k(C) | Role in the paper |
|---|---|---|---|---|---|
| `eurosat` | 64x64 RGB Sentinel-2 | 10 | C x 4 x 4 | 16C | satellite imagery, LEO-pass demo |
| `resisc45` | 128x128 RGB aerial scenes | 45 | C x 8 x 8 | 64C | harder image task |
| `radioml` | 1024-sample IQ frames (2018.01A subset) | 24 | C x 16 | 16C | RF modality |
| `cifar10` | 32x32 upsampled to 64x64 | 10 | C x 4 x 4 | 16C | development only |
| `imagenette` | 128x128 | 10 | C x 8 x 8 | 64C | development only |
| `mstar` | 128x128 SAR chips | 10 | C x 8 x 8 | 64C | loaders only, untrained |

Splits are seeded (seed 42). CIFAR-10 and EuroSAT download through
`torchvision`; RESISC45 uses the split lists `data/resisc45-{train,val,test}.txt`;
RadioML is extracted once with `data/prepare_radioml.py`. The RF pipeline uses
`models/vae1d.py` (Conv1d port of the image VAE) and `models/iq_teacher.py`
(1-D ResNet distillation teacher).

**Validation versus test.** Model selection and the accuracy-vs-SNR tables the
runtime policy reads (`A_C(rho)`) are computed on the validation split. Every
number in the paper is on the test split (`results/final_test/`).

---

## Repository layout

```
IB_ToC/
  CLAUDE.md                 Architecture decisions and mandatory constraints
  EXPERIMENTS.md            Running experiment log (§1–§40), results and findings
  LICENSE                   MIT
  data/
    registry.py             DATASET_META + get_loaders() dispatch, bpp_dim(), slugs
    cifar10.py eurosat.py imagenette.py resisc45.py mstar.py radioml.py
    prepare_radioml.py      One-shot RadioML 2018.01A subset extraction
  models/
    vae.py / vae1d.py       ResNet-UNet VAE (2-D) and its Conv1d port (IQ)
    channel.py              AWGNChannel (L2 power norm + noise)
    classifier.py           System-A heads (conv_se_gap, ...) and System-B ResNet-18
    iq_teacher.py           1-D ResNet teacher for RadioML distillation
    pipeline.py             SystemA / SystemB end-to-end modules
  train/
    pretrain_vae.py         Stage 1: VAE reconstruction pretraining
    finetune_noise.py       Stage 2 (optional): noise-aware VAE fine-tuning
    pretrain_heads.py       Classifier-head warm-up (frozen VAE)
    joint_vib.py            Stage 3: joint VIB training (System A / B), KD, SWA, mixup
    scratch_joint.py        End-to-end no-pretrain baseline
    train_resnet_baseline.py  Clean-input reference classifier (teacher)
  eval/
    snr_sweep.py            SNR sweep; --n_realizations K --combine mrc for repetition
    practical_separation.py Digital baseline: per-image WebP + DVB-S2X ACM or capacity
    separation_baseline.py  Earlier reconstruct-first digital baseline
    aggregate_results.py    Leaderboard from sweep CSVs
    plot_icc_figures.py     Paper figures (acc-vs-SNR, rate-accuracy, recon grid, System B)
    plot_val_figures.py, plot_results.py, plot_experiment_figures.py,
    plot_reconstructions_compare.py, rate_accuracy.py
    eval_external_resnet.py, eval_systemB_pretrained.py   CIFAR-era baselines
  runtime/
    link_adaptive.py        LinkStateMonitor, BottleneckLibrary, LinkAdaptiveSystem
    demo.py                 1-D width selection demo (CIFAR era)
    leo_demo.py             LEO-pass demo: joint (C, K) selection with MRC
    check_library.py        Compatibility check for a checkpoint family
  tests/                    pytest suite (channel, losses, VAE, pipeline, runtime,
                            LEO pass, datasets, resume round-trip, ...)
  checkpoints/              Saved weights; config is encoded in the filename
  results/
    final_test/<tag>/       Test-split sweeps of every paper model
    tier1/<tag>/            Validation sweeps (model selection, A_C curves)
    separation/             Digital-baseline CSVs (*_test.csv = test split)
    leo_pass/               Per-step LEO-pass CSVs
    plots/                  Figures (fig_icc_*.pdf, fig_leo_pass_demo*.pdf)
    logs/                   Queue logs and .done markers
  scripts/                  Experiment queues, run_*.sh (see "Experiment queues")
  main_v6.pdf               The paper (IEEE conference format, 6 pages)
  utils/                    losses.py, metrics.py, visualization.py
```

Checkpoint naming: `joint_nohead_A_<dataset>_C<C>_beta<beta>_conv_se_gap_<tag>.pt`
for System A, `joint_nohead_B_<dataset>_C<C>_beta<beta>_lam<lam>_<tag>.pt`
for System B, `nopretrain_A_..._scratchnoisy.pt` for the end-to-end baseline,
`vae_<dataset>_C<C>_pretrained.pt` for Stage 1, and
`resnet18_<dataset>_teacher.pt` for the reference classifier. CIFAR-10 files
carry no dataset slug.

---

## Setup

Python 3.14, CUDA 13.0, PyTorch 2.12 (pinned in `requirements.txt`).

```bash
python3 -m venv IB_env
source IB_env/bin/activate
pip install -r requirements.txt
python3 -m pytest            # tests/ (pytest.ini sets the defaults)
```

Multiprocessing dataloaders need a `__main__` guard or `--num_workers 0`.

### Getting the data

Datasets are not in the repository. Each loader expects its payload under
`./data` (override with `--data_root`):

| Dataset | How to get it |
|---|---|
| EuroSAT, CIFAR-10 | downloaded automatically by `torchvision` on first use |
| ImageNette | downloaded automatically (fastai `imagenette2-160`) |
| RESISC45 | download `NWPU-RESISC45.zip` from the NWPU authors' page and unzip to `data/NWPU-RESISC45/`; the split lists `data/resisc45-{train,val,test}.txt` are in the repo |
| RadioML 2018.01A | registration-gated download from DeepSig; then `python3 data/prepare_radioml.py` extracts the 24-class subset into `data/radioml/` |
| MSTAR | manual download; loaders only, not used by the paper |

### Checkpoints

Trained weights are not in the repository (`checkpoints/` is ignored). Every
result can be regenerated with the queue scripts below; the paper models
alone take roughly a GPU-day. A release archive of the paper checkpoints is
planned; until then, open an issue if you need a specific file.

---

## Training

All training scripts take `--dataset {cifar10,eurosat,imagenette,mstar,radioml,resisc45}`
and log to Weights & Biases by default (`--wandb_project IB-ToC`; eval scripts
accept `--no_wandb`). Long runs honour `--stop_file results/PAUSE` and
`--resume`.

Stage 1, VAE pretraining, one model per width:

```bash
python3 train/pretrain_vae.py --dataset eurosat --latent_channels 128 --epochs 100
```

Reference classifier (clean input, also the distillation teacher):

```bash
python3 train/train_resnet_baseline.py --dataset eurosat --epochs 30 \
    --augment --random_erasing 0.25 --run_tag teacher
```

Stage 3, joint VIB training. The paper recipe for EuroSAT (tag `kd1.0T2`):

```bash
python3 train/joint_vib.py --dataset eurosat --system A --classifier_arch conv_se_gap \
    --latent_channels 128 --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --epochs 150 --batch_size 64 --no_head_warmup --weight_decay 1e-4 \
    --label_smoothing 0.1 --lr_encoder 1e-4 --lr_head 1e-3 --augment \
    --random_erasing 0.25 --kd_lambda 1.0 --kd_T 2.0 --run_tag kd1.0T2 \
    --stop_file results/PAUSE --resume
```

Per-dataset variants used in the paper:

| Dataset | Tag | Differences from the EuroSAT recipe |
|---|---|---|
| EuroSAT | `kd1.0T2`, `kd1.0T2_snrext15`, `kd1.0T2_snrext20` | KD T=2; extended floors via `--snr_db_min -15 / -20` |
| RESISC45 | `kd1.0T4auxconv_mixraswa`, `..._snrext20` | KD T=4, aux-CE head pretraining, mixup + RandAugment + SWA |
| RadioML | `kd1.0T4`, `kd1.0T4_snrext20` | KD T=4 from `models/iq_teacher.py`, 1-D VAE |
| System B (all) | `frzdec` | `--system B --lam 1.0 --freeze_decoder` |
| End-to-end baseline | `scratchnoisy` | `--no_pretrain`, same channel noise |

The KL weight schedule holds beta at 0.1 for the warm-up epochs, then cosine
anneals to 0.01 (`--beta_warmup`, `--beta_warmup_epochs`, `--beta_anneal_epochs`).
Other knobs: `--lam` (System-B reconstruction weight), `--kd_lambda`/`--kd_T`,
`--swa`, `--mixup_alpha`, `--randaugment`, `--sam_rho`, `--latent_mask_p`.

---

## Evaluation

SNR sweep over `[-20, -10, -3, 0, 1, 3, 5, 10, 20, inf]` dB. The default split
is `test`; pass `--split val` for model selection:

```bash
python3 eval/snr_sweep.py --mode pipeline --system A --dataset eurosat \
    --checkpoint checkpoints/joint_nohead_A_eurosat_C128_beta0.01_conv_se_gap_kd1.0T2.pt \
    --latent_channels 128 --beta 0.01 --split test --no_wandb \
    --results_dir results/final_test/eurosat_kd1.0T2
```

Repetition with maximum-ratio combining (`K` noisy copies averaged before
the head):

```bash
python3 eval/snr_sweep.py ... --n_realizations 16 --combine mrc
```

Digital baseline at a matched channel-use budget (per-image WebP at the best
quality that fits, over an idealized capacity-achieving code or a DVB-S2X
ACM threshold model):

```bash
python3 eval/practical_separation.py --dataset eurosat --budget 2048 --channel capacity --split test
```

Leaderboard and paper figures:

```bash
python3 eval/aggregate_results.py
python3 eval/plot_icc_figures.py        # fig_icc_*.pdf in results/plots/
```

`scripts/run_test_split_eval.sh` re-runs every model that appears in the paper on the
test split (sweeps, digital baselines, LEO pass) and is the source of
`results/final_test/`.

---

## Link-adaptive runtime

`runtime/link_adaptive.py` wraps the trained System-A checkpoints as a
**bottleneck library**: one self-contained pipeline per width, lazily loaded
and cached. `LinkStateMonitor` turns a budget and an SNR estimate into a
width choice, and `LinkAdaptiveSystem.infer(x, B_avail, snr_db)` runs the
selected pipeline.

```python
import torch
from runtime import LinkStateMonitor, BottleneckLibrary, LinkAdaptiveSystem

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
library = BottleneckLibrary("checkpoints", device)
system = LinkAdaptiveSystem(library, LinkStateMonitor())
out = system.infer(x, B_avail=2048, snr_db=float("inf"))
# -> {C, labels, logits, bpp, snr_used, symbols_used, B_avail, feasible}
```

### 1-D width selection (`runtime/demo.py`)

Picks the widest latent that fits: `C* = max{C : k(C) <= B_avail}`.

```bash
python3 runtime/demo.py --mode sweep --snr_db inf --split val --B_avail_list 64 128 256 512 1024 2048
python3 runtime/demo.py --mode single --B_avail 512 --snr_db 0 --split val
```

### LEO pass with joint (C, K) selection (`runtime/leo_demo.py`)

Simulates a 550 km, 600 s pass in 60 steps of 10 s. Link SNR follows the
slant range from the configured zenith value (default `-8` dB) down to the
10-degree horizon (`-18.4` dB). At each step the policy (Algorithm 2 in the
paper) picks the `(C, K)` pair with the highest predicted accuracy subject to
`k(C) * K <= B_avail`, where the prediction reads the validation curve
`A_C(rho)` at the effective SNR `rho + 10 log10 K`. Accuracy is then measured
by real inference on the chosen split.

`B_avail` is the per-image transmit budget in real channel uses. With the
default 512 on EuroSAT, the full-width `C=128` latent (2,048 uses) cannot be
sent at all; the policy moves between `(16, 2)`, `(8, 4)`, and `(4, 8)` as
the link degrades, and never picks `(32, 1)`.

```bash
python3 runtime/leo_demo.py                                   # EuroSAT, B_avail=512, val split
python3 runtime/leo_demo.py --split test --scenario_tag B512_z-8.0dB_test \
    --fig_path results/plots/fig_leo_pass_demo_test.png       # paper figure
python3 runtime/leo_demo.py --B_avail 2048 --scenario_tag B2048
python3 runtime/leo_demo.py --jam_window 240 360 --jam_depth_db 15 \
    --fig_path results/plots/fig_leo_pass_demo_jam.png        # jamming companion
python3 runtime/leo_demo.py --split test --digital \
    --scenario_tag B512_z-8.0dB_test_digital \
    --fig_path results/plots/fig_leo_pass_demo_test_digital.png  # + WebP digital chain
```

`--digital` adds the separated digital baseline to the same pass: each image
is sent as the best WebP encoding that fits the step's capacity bit budget
(or none) and classified by the clean-input teacher. At 512 uses per image
the budget is 5 to 54 bits per step against a 528-bit smallest stream, so
the chain delivers nothing over the whole pass and sits at chance.

Useful flags: `--dataset`, `--ckpt_tag` (default `kd1.0T2_snrext20`),
`--acc_table_dir` (validation sweep CSVs per `C`), `--snr_zenith_db`,
`--k_max`, `--fixed_C` (fixed-rate baselines), `--replot <csv>`.
Outputs: a per-step CSV in `results/leo_pass/` and a three-panel figure (link
SNR, selected `(C, K)`, accuracy against widest-fit and fixed-`C` baselines).

---

## Results (test split, paper numbers)

Top-1 accuracy at the widest paper width, noise-free / `-10` dB. The
reference is the clean-input ResNet-18 that sees the uncompressed input.

| Dataset | C | Two-stage direct (A) | End-to-end from scratch | Reconstruct-first (B) | Reference |
|---|---|---|---|---|---|
| EuroSAT | 128 | 97.2 / 97.0 | 96.7 / 96.8 | 95.2 / 81.8 | 98.3 |
| RESISC45 | 128 | 92.0 / 88.8 | 88.3 / 79.3 | 85.3 / 41.1 | 94.7 |
| RadioML | 32 | 94.1 / 92.9 | 92.4 / 91.3 | 87.9 / 52.9 | 95.2 |

Other findings carried in the paper:

- **Rate–accuracy is nearly flat.** EuroSAT reaches 96.3% at `C=4` (64 real
  channel uses, 0.9% below `C=128`); RadioML peaks at 94.7% at `C=8`.
- **Narrow latents are fragile in deep noise, repetition fixes it.** At
  `-20` dB, EuroSAT `C=4` sent once gives 20.8%; sent 16 times it gives 87.4%,
  matching `C=64` sent once (87.3%) at the same 1,024-use cost.
- **Lowering the training floor to `-20` dB** adds 16.8% (EuroSAT), 24.7%
  (RESISC45), and 23.6% (RadioML) at `-20` dB for at most 0.7% noise-free.
- **LEO pass at 512 uses per image (EuroSAT):** the joint policy holds 93.3%
  mean and 80.1% minimum accuracy over the pass. Widest-fit (`C=32` once)
  gives 92.6% / 74.2%; a fixed `C=8` transmitter averages 66.4%.
- **Digital baseline at matched budget:** at 2,048 uses, WebP over a
  capacity-achieving code reaches 18.0% at 0 dB on EuroSAT against 96.7% for
  the latent; reaching the latent's accuracy needs 11.5x the budget at 0 dB and
  about 800x at `-20` dB.

Full validation sweeps, ablations, retractions, and the val-to-test shifts
are in `EXPERIMENTS.md` (§39 is the test-split re-evaluation). CIFAR-10
development results remain in `CLAUDE.md`.

---

## Experiment queues

Training and evaluation ran as shell queues with `.done` markers in
`results/logs/`, so a queue can be paused (`scripts/pause_tier1.sh`, or touch
`results/PAUSE`) and resumed by re-running it. All queues live in `scripts/` and are run from the
repository root, for example `./scripts/run_eurosat_trial.sh`. The ones behind
the paper:

| Script | Purpose |
|---|---|
| `scripts/run_eurosat_trial.sh`, `scripts/run_resisc45_trial.sh`, `scripts/run_radioml_trial.sh` | teacher, Stage 1, Stage 3, sweep for a new dataset |
| `scripts/run_eurosat_rate_sweep.sh`, `scripts/run_resisc45_rate_sweep.sh`, `scripts/run_radioml_rate_sweep.sh` | width library `C in {4..128}` |
| `scripts/run_snrext_floors.sh` | `-15` / `-20` dB training floors |
| `run_resisc45_auxT4.sh`, `scripts/run_resisc45_mixraswa.sh` | RESISC45 recipe upgrades |
| `run_systemB_matrix.sh`, `scripts/run_*_systemB*.sh` | System B (frozen decoder) |
| `scripts/run_scratch_noisy_queue.sh`, `scripts/run_*_scratch*.sh` | end-to-end baselines |
| `scripts/run_betashock_controls.sh` | KL-schedule ablation |
| `scripts/run_final_test_sweeps.sh`, `scripts/run_test_split_eval.sh` | test-split evaluation |
| `scripts/run_tier{1,2,3,4}_queue.sh`, `scripts/run_*_queue_A.sh` | CIFAR-10 development campaigns |
| `scripts/status_experiments.sh` | one-shot status of all queues |

Follow a running queue with `tail -f results/logs/<name>.log`.

---

## Key design decisions

See `CLAUDE.md` for the full rationale and the mandatory constraints.

- **Two-stage (pretrain + joint VIB)** warm-starts the compressor from a
  reconstruction prior, which keeps it modular across tasks and widths. That
  modularity is what the runtime library exploits.
- **L2 power normalization, not tanh**, implements the average-power
  constraint without saturating gradients.
- **AWGN only.** Fading channels and SNR estimation error are future work.
- **One model per width, SNR sampled per batch.** Each width is one point on
  the rate–accuracy–SNR surface and covers the full band on its own.
- **Repetition with MRC** is the second adaptation axis: it trades channel
  uses for effective SNR, so a narrow latent can serve a deep-noise link.
- **The VIB KL term is the IB objective.** `KL(q(z|x) || N(0,I))` upper-bounds
  `I(X;Z)`, so `CE + beta * KL` optimizes the IB trade-off directly.
- Reproducibility: `torch.manual_seed(42)`, seeded splits, config in checkpoint
  filenames. No CompressAI.

---

## Citation

A preprint is being posted to arXiv; the identifier will appear here once it
is announced. Until then:

```bibtex
@misc{kompella2026linkadaptive,
  title  = {A Link-Adaptive Task-Oriented Communications System Across Image and RF Modalities},
  author = {Kompella, Srihari},
  year   = {2026},
  note   = {Preprint. Code: https://github.com/skkompella/IB_ToC}
}
```

## License

MIT. See `LICENSE`. The datasets are distributed by their respective owners
under their own terms and are not part of this repository.

---

## References

- Tishby et al. (1999) — The information bottleneck method.
- Alemi et al. (2017) — Deep Variational Information Bottleneck.
- Shao, Mao & Zhang (2022, IEEE JSAC) — Learning Task-Oriented Communication for
  Edge Inference: An IB Approach (primary baseline).
- Bourtsoulatze et al. (2019) — Deep Joint Source-Channel Coding for Wireless
  Image Transmission (deep JSCC reference).
- Helber et al. (2019) — EuroSAT. Cheng et al. (2017) — NWPU-RESISC45.
  O'Shea et al. (2018) — RadioML 2018.01A.
