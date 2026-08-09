"""Visualization utilities: image grids and metric curves."""

import os
import math
import torch
import torchvision
import matplotlib
matplotlib.use("Agg")  # headless backend for server/training environments
import matplotlib.pyplot as plt


def show_grid(images: torch.Tensor, nrow: int = 8, title: str = None,
              save_path: str = None, show: bool = False):
    """Save (and optionally display) a grid of images.

    Args:
        images:    [N, C, H, W] tensor in [0, 1]
        nrow:      images per row
        title:     plot title
        save_path: if given, save to this path (creates parent dirs)
        show:      if True, call plt.show() (requires a display)
    Returns:
        fig
    """
    images = images.detach().cpu().clamp(0.0, 1.0)
    grid = torchvision.utils.make_grid(images, nrow=nrow, padding=2, normalize=False)
    grid_np = grid.permute(1, 2, 0).numpy()

    fig, ax = plt.subplots(figsize=(nrow * 1.5, math.ceil(len(images) / nrow) * 1.5))
    ax.imshow(grid_np)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig


def make_recon_grid(originals: torch.Tensor, reconstructions: torch.Tensor,
                    n: int = 8, save_path: str = None):
    """Side-by-side grid: top row = originals, bottom row = reconstructions.

    Args:
        originals:       [N, C, H, W] in [0, 1]
        reconstructions: [N, C, H, W] in [0, 1]
        n:               number of pairs to show
        save_path:       optional save path
    Returns:
        fig
    """
    orig = originals[:n].detach().cpu().clamp(0, 1)
    recon = reconstructions[:n].detach().cpu().clamp(0, 1)
    # Stack so that all originals fill the top row and all reconstructions fill the bottom row.
    # torch.cat([orig, recon]) → [2n, C, H, W]; with nrow=n this gives exactly 2 rows.
    combined = torch.cat([orig, recon], dim=0)   # [2n, C, H, W]
    return show_grid(combined, nrow=n, title="Top: original  |  Bottom: reconstruction",
                     save_path=save_path)


def plot_snr_curve(snr_list, metric_dict: dict, ylabel: str, title: str,
                   save_path: str = None):
    """Plot metric vs SNR, overlaying multiple curves.

    Args:
        snr_list:    list of SNR values (use None or 'inf' for ∞)
        metric_dict: {'label': [values, ...], ...}  — one value per SNR point
        ylabel:      y-axis label (e.g. "PSNR (dB)")
        title:       plot title
        save_path:   optional save path
    Returns:
        fig
    """
    # Replace inf with a large finite value for the x-axis
    x_vals = [25 if (v == float("inf") or v is None) else v for v in snr_list]
    x_labels = [("∞" if (v == float("inf") or v is None) else str(v)) for v in snr_list]

    fig, ax = plt.subplots(figsize=(9, 5))
    for label, values in metric_dict.items():
        ax.plot(x_vals, values, marker="o", linewidth=1.8, label=label)

    ax.set_xticks(x_vals)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_rd_curve(bpp_list: list, psnr_dict: dict, title: str = "Rate-Distortion",
                  save_path: str = None):
    """Rate-distortion curve: PSNR vs bpp for different C values.

    Args:
        bpp_list:   list of bpp values (one per C)
        psnr_dict:  {'C=128': psnr_value, ...} — or a list to match bpp_list
        title:      plot title
        save_path:  optional save path
    Returns:
        fig
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    if isinstance(psnr_dict, dict):
        for label, psnr in psnr_dict.items():
            ax.scatter(bpp_list, [psnr] if not hasattr(psnr, "__len__") else psnr,
                       label=label, s=60, zorder=3)
    else:
        ax.plot(bpp_list, psnr_dict, marker="o", linewidth=1.8)

    ax.set_xlabel("Bitrate (bpp)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return fig
