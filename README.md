# Information Bottleneck in Task-Oriented Communications


Researcher: Srihari Kompella

A research codebase studying the **Information Bottleneck (IB)** problem in a
task-oriented communications setting. An image is compressed by a VAE encoder
into a spatial latent, transmitted over a noisy (AWGN) channel, and used for a
downstream task — classification (System A) or reconstruct-then-classify
(System B). Training uses the **Variational Information Bottleneck (VIB)**
objective, which directly optimizes the rate–accuracy trade-off.

The central contribution is a **two-stage approach** — pretrain the compressor
on reconstruction, then jointly fine-tune under the channel with the VIB loss —
contrasted against end-to-end deep JSCC, and the characterization of the joint
(compression rate C, VIB β, channel SNR) operating surface.

---

## Pipeline

```
Input image X
   |
   v
[VAE encoder] -> (mu, logvar) -> reparameterize -> Z  [B, C, 4, 4]
   |
   v
[L2 power normalization]        (average power constraint, not tanh)
   |
   v
[AWGN channel]                  (non-trainable, differentiable)
   |
   v
Z_noisy
   |
   +--> [VAE decoder]     -> X_hat -> classifier   (System B)
   |
   +--> [classifier head] -> Y_hat                 (System A)
```

- **System A — compressed classifier:** classify the noisy latent directly.
- **System B — reconstructed classifier:** decode the noisy latent, then classify
  the reconstruction (reconstruction acts as a denoising step).

Channel model (AWGN): per-sample L2 power normalization
`z_norm = z / sqrt(mean(z^2) + 1e-8)`, noise std `1 / sqrt(10^(snr_db/10))`,
with `snr_db = inf` treated as a perfect channel. During training the SNR is
sampled per batch from `Uniform(-10, 20) dB` so a single model covers the whole
operational band.

---

## Repository layout

```
IB_ToC/
  CLAUDE.md                 Architecture decisions and design rationale
  data/
    cifar10.py              CIFAR-10 loaders (64x64 upsample, 40k/10k/10k split)
    imagenette.py           ImageNette scaffold (future work, load-only)
  models/
    vae.py                  ResNet-UNet VAE, variable latent_channels C
    channel.py              AWGNChannel (L2 power norm + noise)
    classifier.py           System-A heads (conv_se_gap, ...) and System-B ResNet-18
    pipeline.py             SystemA / SystemB end-to-end modules
  train/
    pretrain_vae.py         Stage 1: VAE reconstruction pretraining
    finetune_noise.py       Stage 2: noise-aware VAE fine-tuning
    pretrain_heads.py       Classifier-head warm-up
    joint_vib.py            Stage 3: joint VIB training (System A / B)
    scratch_joint.py        End-to-end (no-pretrain) joint baseline / JFS
    train_resnet_baseline.py  Clean-image ResNet-18 upper bound
  eval/
    snr_sweep.py            SNR sweep evaluation (VAE recon or pipeline acc)
    rate_accuracy.py        Rate-accuracy (bpp vs acc) curves
    plot_val_figures.py     Publication figures (val split)
    plot_reconstructions_compare.py  Reconstruction comparison grids
  runtime/
    link_adaptive.py        Link-adaptive transmitter (monitor + library + system)
    demo.py                 Link-adaptive demo CLI
  checkpoints/              Saved model weights (config metadata in filenames)
  results/                  CSV logs and results/plots/ figures
  utils/
    losses.py               VIB loss, MSE + KL
    metrics.py              PSNR, SSIM, top-1 accuracy
    visualization.py        Image grids and curve plots
```

---

## Setup

Python 3.14, CUDA 13.0, PyTorch 2.12.

```bash
python3 -m venv IB_env
source IB_env/bin/activate
pip install -r requirements.txt
```

CIFAR-10 downloads automatically on first use (via `torchvision`) into
`./data`. Images are bilinearly upsampled to 64x64 and normalized to [0, 1],
with a 40k / 10k / 10k train / val / test split.

---

## Training

All training scripts are CLI-driven and log to Weights & Biases by default
(`--wandb_project IB-ToC`; pass `--no_wandb` on eval to disable).

Stage 1 — VAE pretraining (one model per latent width C):

```bash
python3 train/pretrain_vae.py --latent_channels 128 --epochs 100
```

Stage 3 — joint VIB training (System A or B):

```bash
# System A, C=128, beta=0.01, with the beta-shock warmup schedule
python3 train/joint_vib.py --system A --latent_channels 128 \
    --beta 0.01 --beta_warmup 0.1 --beta_warmup_epochs 10 \
    --augment --random_erasing 0.25 --run_tag jfsparity_betashock
```

Key knobs: `--beta` (IB trade-off), `--latent_channels` in {4, 8, 16, 32, 64, 128},
`--lam` (System-B reconstruction weight), `--no_pretrain` (end-to-end baseline),
`--lr_encoder` / `--lr_head`.

---

## Evaluation

SNR sweep over `[-20, -10, -3, 0, 1, 3, 5, 10, 20, inf] dB`:

```bash
python3 eval/snr_sweep.py --mode pipeline --system A --split val \
    --checkpoint checkpoints/joint_nohead_A_C128_beta0.01_conv_se_gap_jfsparity_betashock.pt \
    --latent_channels 128 --beta 0.01
```

Figure generation (writes to `results/plots/`):

```bash
python3 eval/plot_val_figures.py             # rate-accuracy + acc-vs-SNR figures
python3 eval/plot_reconstructions_compare.py # reconstruction comparison grids
```

---

## Link-adaptive runtime

`runtime/` adds a **link-adaptive transmitter** on top of the trained System-A
bottleneck library (no retraining). Given a per-transmission bandwidth budget
`B_avail` (channel symbols), a link-state monitor selects the largest bottleneck
that fits:

```
C* = max{ C in {4, 8, 16, 32, 64, 128} : C * 16 <= B_avail }
```

(The latent is C x 4 x 4, so it occupies `C * 16` real channel symbols.) The
`BottleneckLibrary` lazily loads and caches one self-contained `SystemA`
pipeline per C — the conv_se_gap head is C-dependent, so each width is its own
checkpoint.

Demo — sweep across budgets at a fixed SNR to show on-the-fly adaptation:

```bash
python3 runtime/demo.py --mode sweep --snr_db inf --split val \
    --B_avail_list 64 128 256 512 1024 2048
```

```
 B_avail |    C |     bpp |  acc(%)
----------------------------------
      64 |    4 |  0.0156 |   87.98
     128 |    8 |  0.0312 |   88.78
     256 |   16 |  0.0625 |   88.80
     512 |   32 |  0.1250 |   88.68
    1024 |   64 |  0.2500 |   88.37
    2048 |  128 |  0.5000 |   89.21
```

Single operating point (optionally under channel noise):

```bash
python3 runtime/demo.py --mode single --B_avail 512 --snr_db 0 --split val
```

### LEO-pass demo — 2-D (C, K) adaptation with MRC repetition

`runtime/leo_demo.py` simulates a low-Earth-orbit satellite pass (SNR follows
the slant-range profile: worst at the horizon, best at zenith) and adds a
second adaptation knob: the latent can be transmitted **K times** and the
receiver averages the noisy copies before classifying (maximum-ratio
combining, +10·log10(K) dB effective SNR). Each timestep the policy picks the
**(C, K)** pair maximizing predicted accuracy subject to `16·C·K ≤ B_avail`,
using the measured accuracy-vs-SNR curves; the reported accuracy is measured
by real inference on the val split.

Plain English on `B_avail`: it is the per-image transmit budget — how many
channel uses (real-valued symbols) the radio may spend on one image before the
next one arrives (physically, the available time × bandwidth product). One
transmission of a width-C latent costs C×4×4 = 16·C symbols, so `B_avail=512`
affords C=32 sent once, C=8 sent 4×, or C=4 sent 8× — the policy chooses the
split that classifies best at the current SNR. In deep noise, repeating a
narrow latent beats sending a wide one once; at moderate SNR the rule reduces
to the 1-D "widest that fits."

```bash
python3 runtime/leo_demo.py                     # headline: EuroSAT, B_avail=512
python3 runtime/leo_demo.py --jam_window 240 360 --jam_depth_db 15 \
    --fig_path results/plots/fig_leo_pass_demo_jam.png   # jamming companion
```

Outputs: per-step CSV in `results/leo_pass/` and a three-panel figure
(`results/plots/fig_leo_pass_demo.png`): link state, selected (C, K), and
measured accuracy vs the 1-D max-C and fixed-C baselines. The MRC receiver is
also available in the evaluator: `eval/snr_sweep.py --n_realizations K
--combine mrc`.

Programmatic use:

```python
import torch
from runtime import LinkStateMonitor, BottleneckLibrary, LinkAdaptiveSystem

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
monitor = LinkStateMonitor()                       # fail-loud on infeasible budgets
library = BottleneckLibrary("checkpoints", device) # lazy per-C pipelines
system = LinkAdaptiveSystem(library, monitor)

out = system.infer(x, B_avail=2048, snr_db=float("inf"))
# -> {C, labels, logits, bpp, snr_used, symbols_used, B_avail, feasible}
```

---

## Key design decisions

See `CLAUDE.md` for the full rationale. Highlights:

- **Two-stage (pretrain + joint VIB)** warm-starts the compressor from a stable
  reconstruction prior, avoiding competing gradients and keeping the compressor
  modular across tasks.
- **L2 power normalization, not tanh** — implements the physical average-power
  constraint without saturating gradients (standard in deep JSCC).
- **AWGN only for now** — tractable, interpretable baseline; fading channels are
  future work.
- **One model per C, SNR sampled per batch** — each C is one point on the
  rate-accuracy-SNR surface; per-batch SNR yields a single model covering the
  full noise range. Rate is reported as `bpp = C * 16 / 4096`.
- **VIB KL as the IB objective** — `KL(q(z|x) || N(0,I))` upper-bounds `I(X;Z)`,
  so the `CE + beta * KL` loss directly optimizes the IB trade-off.

---

## References

- Tishby et al. (1999) — The information bottleneck method.
- Alemi et al. (2017) — Deep Variational Information Bottleneck.
- Shao, Mao & Zhang (2022, IEEE JSAC) — Learning Task-Oriented Communication for
  Edge Inference: An IB Approach (primary baseline).
- Bourtsoulatze et al. (2019) — Deep Joint Source-Channel Coding for Wireless
  Image Transmission (deep JSCC reference).
