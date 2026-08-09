# Project: Information Bottleneck (IB) in Task-Oriented Communications

**Researcher:** Srihari Kompella

---

## Headline Results (CIFAR-10, validation split)

The two-stage approach (pretrain compressor, then joint VIB fine-tune under the
channel) **decisively beats the prior CompressAI implementation** and lands
within ~2 pp of a clean-image ResNet-18 upper bound — while operating on a tiny
compressed latent transmitted over a noisy channel.

| System | Best top-1 acc | Prior implementation | Gain |
|---|---|---|---|
| **System A** (compressed classifier, C=128, ∞-SNR) | **89.3%** | 64.70% | **+24.6 pp** |
| **System B** (reconstruct-then-classify, C=128, ∞-SNR) | **88.9%** | 78.67% | **+10.2 pp** |
| **JFS** (end-to-end scratch, C=128, ∞-SNR) | **90.0%** | — | best single point |
| ResNet-18 clean upper bound (no bottleneck, no channel) | 91.8% | — | reference ceiling |

### Why these are good
- **System A closed almost the entire gap to the clean ceiling.** 89.3% vs the
  91.8% ResNet-18 upper bound — a model that classifies directly from a noisy,
  power-constrained latent is within ~2.5 pp of one that sees the full clean image.
- **The +24.6 pp jump on System A** is the standout result. The prior 64.7%
  ceiling came from a black-box CompressAI GMM latent + a weak classifier; the
  pretrained spatial VAE latent + conv_se_gap head + noise-aware joint training
  removes that ceiling entirely.
- **Noise robustness is dramatically better.** Prior System A collapsed to 10%
  (random chance) at -20 dB and cliffed below -3 dB. The new System A C=128 holds
  **88.9% at -10 dB** and still **79.9% at -20 dB** — a graceful degradation
  curve instead of a cliff. This is the payoff of per-batch SNR sampling
  (noise-aware training).
- **The bottleneck barely costs accuracy.** Even at C=4 (0.0156 bpp, a 32x
  smaller latent than C=128) System A holds **88.1%** at ∞-SNR. The rate–accuracy
  curve is nearly flat across C ∈ {4 … 128}.

### System A — accuracy vs SNR (val %, β=0.01, conv_se_gap, β-shock schedule)

| C | bpp | -20 | -10 | -3 | 0 | 1 | 3 | 5 | 10 | 20 | ∞ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4   | 0.0156 | 15.6 | 64.5 | 87.4 | 87.7 | 88.0 | 88.1 | 87.8 | 88.1 | 88.1 | **88.1** |
| 8   | 0.0312 | 16.9 | 78.1 | 88.5 | 88.7 | 88.8 | 88.7 | 88.7 | 88.9 | 88.9 | **88.9** |
| 16  | 0.0625 | 37.2 | 87.7 | 88.8 | 88.7 | 88.8 | 88.8 | 88.8 | 89.0 | 88.9 | **88.9** |
| 32  | 0.125  | 33.8 | 88.0 | 88.3 | 88.5 | 88.3 | 88.5 | 88.5 | 88.5 | 88.5 | **88.5** |
| 64  | 0.25   | 71.5 | 87.6 | 88.5 | 88.5 | 88.5 | 88.4 | 88.5 | 88.5 | 88.5 | **88.5** |
| 128 | 0.5    | 79.9 | 88.9 | 89.0 | 89.2 | 89.3 | 89.3 | 89.3 | 89.3 | 89.3 | **89.3** |

### System B — accuracy vs SNR (val %, untrained-ResNet / randclf winner)

| C | bpp | -20 | -10 | -3 | 0 | ∞ |
|---|---|---|---|---|---|---|
| 4   | 0.0156 | 24.7 | 70.6 | 87.7 | 88.1 | **88.3** |
| 8   | 0.0312 | 31.1 | 81.1 | 88.6 | 88.6 | **88.8** |
| 16  | 0.0625 | 37.9 | 87.7 | 88.6 | 89.2 | **89.4** |
| 32  | 0.125  | 43.7 | 87.9 | 88.5 | 89.1 | **89.2** |
| 64  | 0.25   | 52.9 | 87.4 | 88.3 | 88.7 | **89.3** |
| 128 | 0.5    | 55.7 | 87.3 | 88.5 | 88.7 | **88.9** |

### Rate–accuracy story (∞-SNR)
- **System B wins the mid-rate band** (C=16/32/64), peaking at **89.4% at C=16**
  (0.0625 bpp) — reconstruction acts as an effective denoiser.
- The two systems **tie at the smallest bottleneck** (C=4, ~88.1–88.3%).
- **System A overtakes at the largest** (C=128: 89.3% vs 88.9%).
- All operating points sit ~1.5–3 pp below the ResNet-18 clean ceiling, with JFS
  (90.0%) the single best point.
- β sweep (System A, C=128, ∞-SNR): **β=0.01 → 89.3%** clearly beats
  β∈{0.001, 0.0025, 0.005} (all ~87.7%), confirming β=0.01 as the operating point.

### Link-adaptive runtime (System A, val, ∞-SNR)
The `runtime/` transmitter picks the largest bottleneck that fits a bandwidth
budget `B_avail` (`C* = max{C : C·16 ≤ B_avail}`) and reuses the trained
checkpoints — no retraining. Accuracy stays in the **88–89% band across every
budget** while the rate adapts on the fly:

| B_avail | C | bpp | acc(%) |
|---|---|---|---|
| 64   | 4   | 0.0156 | 87.98 |
| 128  | 8   | 0.0312 | 88.78 |
| 256  | 16  | 0.0625 | 88.80 |
| 512  | 32  | 0.125  | 88.68 |
| 1024 | 64  | 0.25   | 88.37 |
| 2048 | 128 | 0.5    | 89.21 |

Result CSVs live in `results/`; figures in `results/plots/`
(`fig_acc_vs_snr_systemA/B.png`, `fig_rate_accuracy_combined.png`,
`fig_recon_across_bottlenecks.png`, `fig_recon_systemB_C{4,128}_noise.png`).

---

## Project Overview

This project investigates the **Information Bottleneck (IB) problem** in a
task-oriented communications context with image data. The goal is to transmit
compressed image representations over a noisy channel while maximizing downstream
task performance (classification and/or reconstruction), using the Variational
Information Bottleneck (VIB) as the training objective.

The system simulates a communication pipeline where:
1. An image is compressed by a VAE encoder into a latent representation Z
2. Z is transmitted over a noisy channel (AWGN)
3. The received (noisy) Z is used for downstream tasks: classification and/or reconstruction

This is a **research experiment** aimed at producing novel results for a paper. The novelty angles are:
- Pretrain + joint VIB training vs. end-to-end deep JSCC (the two-stage approach is the contribution)
- Applying the IB framework to a structured spatial VAE latent (not a flat feature vector)
- Characterizing the joint (compression rate C, VIB β, SNR) operating surface
- The noisy channel applied to the VAE latent is underexplored in the IB literature
- **A link-adaptive transmitter that selects the bottleneck width on the fly from a bandwidth budget**

---

## Architecture Overview

```
Input Image X
     │
     ▼
[VAE Encoder] → (mu, logvar) → reparameterize → Z  [B, C, H_z, W_z]
     │
     ▼
[L2 Power Normalization]  (NOT tanh — see note below)
     │
     ▼
[AWGN Channel Layer]  (non-trainable, differentiable)
     │
     ▼
Z_noisy  [B, C, H_z, W_z]
     │
     ├──→ [VAE Decoder] → X_hat  (System B: reconstruction task)
     │
     └──→ [Classifier Head] → Y_hat  (System A: classification task)
```

### System A — Compressed Classifier
- Classify directly from the noisy latent Z_noisy
- No reconstruction step
- Winning head: `conv_se_gap` (Conv 1x1 + BN + ReLU + Squeeze-Excite + GAP + MLP);
  it is **C-dependent** (`Linear(C, 256)`) so each C has its own checkpoint.

### System B — Reconstructed Classifier
- Decode Z_noisy → X_hat, then classify X_hat
- Reconstruction serves as a denoising step before classification
- Winning variant: **randomly-initialized ResNet-18 classifier** (`randclf`),
  which outperformed the ImageNet-pretrained ResNet-18 on this task.

---

## Training Stages

### Stage 1: VAE Pretraining
- Train VAE encoder + decoder on reconstruction only
- Loss: `MSE(x_hat, x) + beta_pretrain * KL(q(z|x) || N(0,I))`
- `beta_pretrain = 1.0` (standard VAE, no compression pressure)
- **No noise injected during pretraining** — compressor learns clean representations first
- Save checkpoint per latent channel count C: `vae_C{C}_pretrained.pt`

### Stage 2: Noise-Aware Fine-tuning (optional intermediate step)
- Load pretrained VAE, inject AWGN with `snr_db ~ Uniform(-10, 20)` per batch
- Same loss as Stage 1 — tests if reconstruction robustness improves with noise-aware training

### Stage 3: Joint VIB Training (main contribution)
- Load pretrained VAE checkpoint (warm start — this is critical)
- Jointly fine-tune VAE encoder + decoder (optional) + classifier head
- Loss: `L_VIB = CrossEntropy(y_hat, y) + beta * KL(q(z|x) || N(0,I))`
- `beta` controls the IB trade-off: compression aggressiveness vs. classification accuracy
- AWGN injected during training: `snr_db ~ Uniform(-10, 20)` per batch
- **β-shock schedule (the winning recipe):** hold β=0.1 for epochs 1–10, cosine
  anneal to 0.01 over epochs 11–20, then hold 0.01 for the rest. LRs: encoder
  1e-4, head 1e-3. Augment + random-erasing 0.25. Tag: `jfsparity_betashock`.
- Save checkpoint per (C, beta): `joint_nohead_A_C{C}_beta{beta}_conv_se_gap_jfsparity_betashock.pt`

---

## Key Design Decisions (Rationale)

### Why two-stage pretraining + joint training (not end-to-end deep JSCC)?
- Warm-starting the compressor from a good reconstruction prior avoids competing gradients in early training
- The pretrained compressor has a stable, semantically meaningful latent before VIB kicks in
- The compressor becomes modular and reusable across tasks (plug-and-play classifier heads) — this is exactly what the link-adaptive runtime exploits
- This is the primary architectural novelty vs. Shao et al. (2022 JSAC) which does not pretrain
- **Result:** end-to-end JFS scores 90.0% and two-stage System A scores 89.3% at
  C=128 — the two-stage model is competitive while being modular and reusable.

### Why L2 power normalization (not tanh)?
- tanh saturates and kills gradients for large activations — hurts compressor learning
- L2 normalization is the standard in deep JSCC literature (Bourtsoulatze et al. 2019)
- Implements the physically correct average power constraint: `E[||z||²] ≤ P`
- Implementation: `z_norm = z / (sqrt(mean(z**2) + 1e-8))`

### Why AWGN only (for now)?
- AWGN is the standard baseline in all major deep JSCC papers
- Tractable, interpretable, no additional parameters
- Rayleigh/Rician fading are planned for future work once the AWGN pipeline is validated

### Why a single model for multiple noise levels?
- During training, SNR is sampled uniformly per batch: `snr_db ~ Uniform(-10, 20)`
- This trains a single model that generalizes across the full SNR range
- **Result:** the graceful degradation curve (88.9% at -10 dB, 79.9% at -20 dB for
  System A C=128) is the direct payoff — no per-SNR retraining and no cliff.

### Why vary C (latent channel count) across experiments rather than within one model?
- Each C value = one pretrained model = one point on the rate-accuracy-SNR surface
- Trained one model per C ∈ {4, 8, 16, 32, 64, 128}, each covering the full SNR range
- Approximate bitrate: `bpp ≈ C × H_z × W_z / (H_img × W_img)` = `C × 16 / 4096`
  - e.g. C=128, spatial 4×4, images 64×64: `128×16/4096 = 0.5 bpp`
- The six self-contained checkpoints are exactly the bottleneck library the
  link-adaptive runtime selects from.

### Why the VAE KL term serves as the IB objective?
- IB objective: `min I(X;Z) - β·I(Z;Y)`
- VIB approximation: KL(q(z|x) || N(0,I)) upper-bounds I(X;Z)
- The VIB loss `CE + β·KL` directly optimizes the IB trade-off
- β in the VIB loss and β in the IB objective are the **same parameter**
- The channel noise additionally reduces I(X;Z) physically — two complementary compression mechanisms
- **Result:** β=0.01 is the empirical sweet spot (89.3% vs ~87.7% at smaller β).

---

## VAE Model

**Source:** `github.com/pi-tau/vae` — ResNet-UNet encoder/decoder, spatial latent.
**Key modification:** `latent_channels` (C) is a constructor argument so it can be varied.
**For ImageNette (future):** `github.com/LukeDitria/CNN-VAE` for 128×128 images.
**Do NOT use:** CompressAI models (black-box latent, fixed channels, not CIFAR-trained — this was the prior implementation's 64.7% ceiling), QARV/lossy-vae.

---

## Datasets

### CIFAR-10 (primary)
- 60k images, 10 classes, 32×32 RGB
- **Upsample to 64×64** (bilinear) — needed for VAE spatial pooling to produce 4×4 latent
- Normalize to [0, 1]
- Split: **40k train / 10k val / 10k test** (all reported numbers are the val split)
- Download via `torchvision.datasets.CIFAR10`

### ImageNette (future — scaffold only)
- Subset of ImageNet, 10 classes; resize to 128×128; same DataLoader interface. Do not train on this yet.

---

## Channel Layer Implementation

```python
class AWGNChannel(nn.Module):
    """Non-trainable differentiable AWGN channel layer.

    During training: snr_db is sampled uniformly per batch.
    During eval: snr_db is a fixed value for the SNR sweep.
    """
    def __init__(self, snr_db_min=-10.0, snr_db_max=20.0):
        super().__init__()
        self.snr_db_min = snr_db_min
        self.snr_db_max = snr_db_max

    def forward(self, z, snr_db=None):
        # per-sample L2 power normalization (average power constraint)
        rms = torch.sqrt(torch.mean(z ** 2, dim=[1, 2, 3], keepdim=True) + 1e-8)
        z_norm = z / rms
        if snr_db is None:
            snr_db = torch.FloatTensor(1).uniform_(
                self.snr_db_min, self.snr_db_max).item()
        if math.isinf(snr_db) and snr_db > 0:
            return z_norm, snr_db                  # perfect channel
        snr_linear = 10 ** (snr_db / 10.0)
        noise_std = 1.0 / (snr_linear ** 0.5)
        return z_norm + noise_std * torch.randn_like(z_norm), snr_db
```

---

## VIB Loss

```python
def vib_loss(x_hat, x, mu, logvar, y_hat, y, beta):
    recon = F.mse_loss(x_hat, x, reduction='mean')                 # System B
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())  # IB compression term
    ce = F.cross_entropy(y_hat, y)
    return ce + beta * kl, recon, kl, ce                           # VIB objective
```

For Stage 1 (pretraining), use: `recon + beta_pretrain * kl` with no CE term.

---

## Evaluation Protocol

- **SNR sweep:** `[-20, -10, -3, 0, 1, 3, 5, 10, 20, inf]` dB (`inf` = perfect channel).
- **Beta sweep:** `[0.001, 0.0025, 0.005, 0.01]` (System A, C=128) — winner β=0.01.
- **Latent channel sweep:** `C ∈ {4, 8, 16, 32, 64, 128}`.
- **Metrics:** top-1 accuracy, PSNR/SSIM (System B recon), bpp, train/val loss.
- **Reference line:** ResNet-18 clean-CIFAR upper bound = **91.8%**.
- All headline numbers above are the **validation split**.

### Key result plots (in `results/plots/`)
1. `fig_acc_vs_snr_systemA.png` / `fig_acc_vs_snr_systemB.png` — acc vs SNR, all C + JFS + ResNet line
2. `fig_rate_accuracy_combined.png` — System A vs B rate–accuracy overlay (∞-SNR)
3. `fig_recon_across_bottlenecks.png` — VAE recon sharpening C=4 → C=128
4. `fig_recon_systemB_C{4,128}_noise.png` — recon vs channel SNR

---

## File Structure

```
project/
├── CLAUDE.md                  # This file
├── README.md                  # Project README (setup, usage, results)
├── data/
│   ├── cifar10.py             # get_cifar10_loaders(...) → (train, val, test)
│   └── imagenette.py          # scaffold only
├── models/
│   ├── vae.py                 # VAE(latent_channels): encode/decode/reparameterize
│   ├── channel.py             # AWGNChannel
│   ├── classifier.py          # ClassifierA (conv_se_gap, ...) + build_classifier_B (ResNet-18)
│   └── pipeline.py            # SystemA / SystemB
├── train/
│   ├── pretrain_vae.py        # Stage 1
│   ├── finetune_noise.py      # Stage 2
│   ├── pretrain_heads.py      # head warm-up
│   ├── joint_vib.py           # Stage 3 (System A / B)
│   ├── scratch_joint.py       # end-to-end JFS baseline
│   └── train_resnet_baseline.py  # clean ResNet-18 upper bound
├── eval/
│   ├── snr_sweep.py           # SNR sweep (load_pipeline + evaluate)
│   ├── rate_accuracy.py       # bpp vs accuracy curves
│   ├── plot_val_figures.py    # publication figures (val)
│   └── plot_reconstructions_compare.py
├── runtime/                   # link-adaptive transmitter (inference only)
│   ├── link_adaptive.py       # LinkStateMonitor, BottleneckLibrary, LinkAdaptiveSystem
│   └── demo.py                # CLI: single / sweep
├── checkpoints/               # Saved weights (config metadata in filenames)
├── results/                   # CSV logs and results/plots/ figures
└── utils/
    ├── losses.py              # VIB loss, MSE+KL
    ├── metrics.py             # PSNR, SSIM, accuracy
    └── visualization.py       # image grids, curve plots
```

---

## Link-Adaptive Runtime (inference layer)

`runtime/` ties a **link-state monitor** to a **bottleneck library** of the six
self-contained System-A checkpoints. Given a bandwidth budget `B_avail` (channel
symbols), it picks `C* = max{C ∈ {4,8,16,32,64,128} : C·16 ≤ B_avail}` (the latent
is C×4×4 → C·16 symbols), encodes, transmits over AWGN, and classifies. No
retraining; pipelines are lazily loaded and cached.

```bash
python3 runtime/demo.py --mode sweep --snr_db inf --split val \
    --B_avail_list 64 128 256 512 1024 2048
```

---

## Important References

- Tishby et al. (1999) — The information bottleneck method
- Alemi et al. (2017) — Deep Variational Information Bottleneck (VIB)
- Shao, Mao & Zhang (2022, IEEE JSAC) — Learning Task-Oriented Communication for Edge Inference: An IB Approach — **primary baseline**
- Bourtsoulatze et al. (2019) — Deep Joint Source-Channel Coding for Wireless Image Transmission — **deep JSCC reference**
- Cheng et al. (2020) — Learned Image Compression with Discretized GMM (CompressAI) — **prior implementation (the 64.7% ceiling)**

---

## Prior Results (the baselines that were beaten)

From the previous implementation (GMM compressor from CompressAI):

**System A — Compressed Classifier:** ∞ 64.70%, 20dB 64.60%, 10dB 64.29%, 1dB
64.32%, -3dB 57.11%, -10dB 28.38%, -20dB 10.00% (random chance).

**System B — Reconstructed Classifier:** ∞ 78.67%, 20dB 77.58%, 10dB 78.38%, 1dB
75.42%, -3dB 65.46%, -10dB 29.17%, -20dB 10.00%.

Known issues that the new implementation fixed: tanh power limiting (→ L2 power
norm), CompressAI GMM not trained on CIFAR-10 (→ pretrained spatial VAE), weak
custom CNN classifier (→ conv_se_gap / ResNet-18), and no noise-aware training
(→ per-batch SNR sampling, which removed the sub--3dB cliff).

---

## Notes for Claude Code (mandatory constraints — these OVERRIDE defaults)

- Always check this file first for architectural decisions before writing code
- The L2 power normalization is mandatory — do NOT use tanh
- The channel layer must be non-trainable (no `nn.Parameter` inside it)
- During training, SNR must be sampled per batch, not fixed
- The VAE reparameterization trick must be preserved — `z = mu + eps * exp(0.5 * logvar)`; in eval mode it returns `mu` (deterministic)
- KL loss must use the full per-element formula: `-0.5 * mean(1 + logvar - mu^2 - exp(logvar))`
- Do not use CompressAI for this project
- ImageNette work is future — scaffold only, do not train on it
- Use `torch.manual_seed(42)` and `numpy.random.seed(42)` for reproducibility
- Save checkpoints with full config metadata (C, beta, snr_range, epoch) in filename
- Do not commit to git unless explicitly asked
- For long runs, provide a terminal follow/verification command
- Environment: Python 3.14, `source IB_env/bin/activate`, run with `python3`. Multiprocessing dataloaders need a `__main__` guard or `num_workers=0`.
