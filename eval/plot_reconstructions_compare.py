#!/usr/bin/env python3
"""Two reconstruction-comparison figures:

  fig_recon_across_bottlenecks.png
      Original vs VAE reconstruction across latent-channel bottlenecks
      C in {4,8,16,32,64,128} (clean, no channel) -> pure compression effect.

  fig_recon_systemB_C4_noise.png
      System-B reconstructions at C=4 after the AWGN channel at a range of
      SNRs {inf,20,10,0,-3,-10,-20 dB} -> effect of channel noise.
"""
import os
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.vae import VAE
from models.channel import AWGNChannel
from models.classifier import build_classifier_B
from models.pipeline import SystemB
from data.cifar10 import get_cifar10_loaders

CKPT = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
PLOTS = os.path.join(os.path.dirname(__file__), "..", "results", "plots")
os.makedirs(PLOTS, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)


def get_samples():
    """One fixed batch from the test split: 6 images from distinct classes."""
    _, _, test_dl = get_cifar10_loaders(data_root="./data", batch_size=64,
                                        num_workers=0)
    x_all, y_all = next(iter(test_dl))
    chosen, seen = [], set()
    for i in range(len(y_all)):
        c = int(y_all[i])
        if c not in seen:
            seen.add(c)
            chosen.append(i)
        if len(chosen) == 6:
            break
    return x_all[chosen].to(DEVICE)


def to_img(t):
    return t.detach().cpu().permute(0, 2, 3, 1).clamp(0, 1).numpy()


# ===========================================================================
# Figure 1 — reconstruction across bottlenecks (clean VAE, no channel)
# ===========================================================================
def fig_bottlenecks(X):
    N = X.shape[0]
    Cs = [4, 8, 16, 32, 64, 128]
    recons = {}
    for C in Cs:
        vae = VAE(latent_channels=C).to(DEVICE)
        ck = torch.load(os.path.join(CKPT, f"vae_C{C}_pretrained.pt"),
                        map_location=DEVICE, weights_only=True)
        vae.load_state_dict(ck["state_dict"])
        vae.eval()
        with torch.no_grad():
            mu, logvar = vae.encode(X)     # eval => use mu (deterministic)
            x_hat = vae.decode(mu)
        recons[C] = to_img(x_hat)
        del vae
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    cols = 1 + len(Cs)
    orig = to_img(X)
    fig, axes = plt.subplots(N, cols, figsize=(cols * 1.5, N * 1.5))
    col_titles = ["Original"] + [f"C={C}\n({C*16/4096:.3f} bpp)" for C in Cs]
    for r in range(N):
        axes[r, 0].imshow(orig[r])
        for j, C in enumerate(Cs):
            axes[r, j + 1].imshow(recons[C][r])
        for j in range(cols):
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([])
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=16)
    fig.suptitle("VAE reconstruction across latent bottlenecks (clean, no channel)",
                 fontsize=19, y=1.02)
    fig.tight_layout()
    path = os.path.join(PLOTS, "fig_recon_across_bottlenecks.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


# ===========================================================================
# Figure 2 — System B reconstructions at C=4 across AWGN SNRs
# ===========================================================================
def fig_systemB_noise(X, C=4, outname="fig_recon_systemB_C4_noise.png"):
    N = X.shape[0]
    vae = VAE(latent_channels=C).to(DEVICE)
    channel = AWGNChannel().to(DEVICE)
    clf = build_classifier_B(pretrained=False).to(DEVICE)
    pipe = SystemB(vae, channel, clf).to(DEVICE)
    ck = torch.load(os.path.join(CKPT,
                    f"joint_B_C{C}_beta0.01_lam1.0_systemB_joint_randclf.pt"),
                    map_location=DEVICE, weights_only=True)
    pipe.load_state_dict(ck["state_dict"])
    pipe.eval()

    snrs = [float("inf"), 20.0, 10.0, 0.0, -3.0, -10.0, -20.0]
    names = ["∞ dB", "20 dB", "10 dB", "0 dB", "−3 dB", "−10 dB", "−20 dB"]
    recons = []
    with torch.no_grad():
        for s in snrs:
            _, x_hat, _, _, _ = pipe(X, snr_db=s)
            recons.append(to_img(x_hat))

    cols = 1 + len(snrs)
    orig = to_img(X)
    fig, axes = plt.subplots(N, cols, figsize=(cols * 1.5, N * 1.5))
    col_titles = ["Original"] + names
    for r in range(N):
        axes[r, 0].imshow(orig[r])
        for j in range(len(snrs)):
            axes[r, j + 1].imshow(recons[j][r])
        for j in range(cols):
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([])
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=9)
    fig.suptitle(f"System B reconstructions at C={C} ({C*16/4096:.3f} bpp) vs channel SNR",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    path = os.path.join(PLOTS, outname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    X = get_samples()
    fig_bottlenecks(X)
    fig_systemB_noise(X, C=4, outname="fig_recon_systemB_C4_noise.png")
    fig_systemB_noise(X, C=128, outname="fig_recon_systemB_C128_noise.png")
    print("done")
