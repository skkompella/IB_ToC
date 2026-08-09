"""Generate all 6 publication plots for the IB-ToC paper.

Loads pre-computed eval CSVs from results/ and produces:
    1. accuracy_vs_snr_systems.png     — System A vs B at C=128, β=0.01
    2. accuracy_vs_snr_beta_sweep.png  — β sweep (two panels: A and B)
    3. rate_accuracy_curve.png         — bpp vs accuracy @ SNR=10dB
    4. beta_snr_heatmap.png            — accuracy heatmap over (β, SNR)
    5. system_B_reconstruction.png     — example reconstructions (requires ckpt)
    6. ablation_pretrain_vs_random.png — MOST IMPORTANT: pretrained vs random init

Usage:
    # All plots except Plot 5 (no checkpoint needed)
    python eval/plot_results.py

    # Include Plot 5 (System B reconstructions)
    python eval/plot_results.py \\
        --sys_b_ckpt checkpoints/joint_B_C128_beta0.01_lam1.0.pt

    # Custom results directory
    python eval/plot_results.py --results_dir /path/to/results
"""

import os
import sys
import csv
import re
import math
import argparse
from collections import defaultdict
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── Constants ─────────────────────────────────────────────────────────────────

# Prior GMM baselines (hand-coded from published results)
GMM_BASELINE = {
    "A": 64.7,   # System A @ ∞ SNR (%)
    "B": 78.7,   # System B @ ∞ SNR (%)
}

SNR_VALS    = [-20, -10, -3, 0, 1, 3, 5, 10, 20, float("inf")]
SNR_NUMERIC = [-20, -10, -3, 0, 1, 3, 5, 10, 20, 25]   # 25 is display point for ∞
SNR_LABELS  = ["-20", "-10", "-3", "0", "1", "3", "5", "10", "20", "∞"]
SNR_TO_X    = {v: n for v, n in zip(SNR_VALS, SNR_NUMERIC)}

C_TO_BPP = {16: 0.0625, 32: 0.125, 64: 0.25, 128: 0.5}
BETAS     = [0.0, 0.001, 0.01, 0.1, 1.0]


# ── Data loading helpers ──────────────────────────────────────────────────────

def _snr_parse(s: str) -> float:
    return float("inf") if s == "inf" else float(s)


def load_eval_csv(path: str) -> dict:
    """Load eval_*.csv → dict keyed by numeric SNR value."""
    data = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            snr = _snr_parse(row["snr_db"])
            data[snr] = {
                "accuracy": float(row["accuracy"]),
                "psnr":     float(row["psnr"]),
                "ssim":     float(row["ssim"]),
                "bpp_kl":   float(row["bpp_kl"]),
                "bpp_dim":  float(row["bpp_dim"]),
            }
    return data


def _parse_eval_fname(fname: str):
    """Returns (system, C, beta, lam, is_nopretrain) or None."""
    base = os.path.basename(fname).replace(".csv", "")
    is_nopretrain = base.endswith("_nopretrain")
    if is_nopretrain:
        base = base[: -len("_nopretrain")]
    m = re.match(r"eval_([AB])_C(\d+)_beta([0-9.]+)(?:_lam([0-9.]+))?$", base)
    if m is None:
        return None
    return (
        m.group(1),                                               # system
        int(m.group(2)),                                          # C
        float(m.group(3)),                                        # beta
        float(m.group(4)) if m.group(4) is not None else 1.0,    # lam
        is_nopretrain,
    )


def load_all_evals(results_dir: str):
    """Returns (evals_pretrain, evals_nopretrain) nested dicts.

    Structure: evals[system][C][beta][lam] = {snr_db → metrics_dict}
    """
    pretrain   = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    nopretrain = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    for fpath in sorted(glob(os.path.join(results_dir, "eval_*.csv"))):
        parsed = _parse_eval_fname(fpath)
        if parsed is None:
            continue
        system, C, beta, lam, is_np = parsed
        data = load_eval_csv(fpath)
        if is_np:
            nopretrain[system][C][beta][lam] = data
        else:
            pretrain[system][C][beta][lam] = data

    return pretrain, nopretrain


# ── Series extractors ─────────────────────────────────────────────────────────

def acc_series(data: dict) -> list:
    """Accuracy (%) in SNR_VALS order."""
    return [data.get(s, {}).get("accuracy", float("nan")) * 100 for s in SNR_VALS]


def acc_at(data: dict, snr_db: float) -> float:
    row = data.get(snr_db)
    return float("nan") if row is None else row["accuracy"] * 100


# ── Shared axis helpers ───────────────────────────────────────────────────────

def _setup_snr_xaxis(ax):
    ax.set_xticks(SNR_NUMERIC)
    ax.set_xticklabels(SNR_LABELS, fontsize=9)
    ax.set_xlim(SNR_NUMERIC[0] - 1, SNR_NUMERIC[-1] + 1)
    ax.set_xlabel("SNR (dB)", fontsize=11)


def _clean(ax):
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)


# ── Plot 1: System A vs B ─────────────────────────────────────────────────────

def plot1_systems(pretrain, plots_dir):
    C, beta = 128, 0.01
    fig, ax = plt.subplots(figsize=(7, 4.5))

    specs = [
        ("A", beta, 1.0, "System A (β=0.01)",       "#2980b9", "o", "-"),
        ("B", beta, 1.0, "System B (β=0.01, λ=1.0)", "#e74c3c", "s", "-"),
    ]

    for sys, b, lam, label, color, marker, ls in specs:
        data = pretrain.get(sys, {}).get(C, {}).get(b, {}).get(lam)
        if data is None:
            continue
        ax.plot(SNR_NUMERIC, acc_series(data),
                color=color, marker=marker, linestyle=ls,
                linewidth=2, markersize=5, label=label, zorder=3)

    ax.axhline(GMM_BASELINE["A"], color="#2980b9", linestyle=":", linewidth=1.2,
               alpha=0.55, label=f"GMM sys A ({GMM_BASELINE['A']}%)")
    ax.axhline(GMM_BASELINE["B"], color="#e74c3c", linestyle=":", linewidth=1.2,
               alpha=0.55, label=f"GMM sys B ({GMM_BASELINE['B']}%)")

    _setup_snr_xaxis(ax)
    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11)
    ax.set_title("System A vs. System B  (C=128, β=0.01)", fontsize=12)
    ax.legend(fontsize=9, loc="lower right")
    _clean(ax)
    fig.tight_layout()
    path = os.path.join(plots_dir, "accuracy_vs_snr_systems.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot 1: {path}")


# ── Plot 2: β sweep ───────────────────────────────────────────────────────────

def plot2_beta_sweep(pretrain, plots_dir):
    C = 128
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=False)

    for ax, system in zip(axes, ["A", "B"]):
        sys_data = pretrain.get(system, {}).get(C, {})
        betas_present = sorted(sys_data.keys())
        if not betas_present:
            ax.text(0.5, 0.5, f"No data (System {system}, C={C})",
                    ha="center", va="center", transform=ax.transAxes, color="gray")
        else:
            cmap = plt.cm.viridis
            n = len(betas_present)
            for i, beta in enumerate(betas_present):
                data = next(iter(sys_data[beta].values()), None)
                if data is None:
                    continue
                color = cmap(i / max(n - 1, 1))
                ax.plot(SNR_NUMERIC, acc_series(data),
                        color=color, marker="o", linewidth=1.8, markersize=4,
                        label=f"β={beta}")
            ax.axhline(GMM_BASELINE[system], color="gray", linestyle=":", linewidth=1.2,
                       alpha=0.7, label=f"GMM ({GMM_BASELINE[system]}%)")

        _setup_snr_xaxis(ax)
        ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11)
        ax.set_title(f"System {system}  (C={C})", fontsize=12)
        ax.legend(fontsize=8, loc="lower right")
        _clean(ax)

    fig.suptitle("IB Trade-off: β Sweep", fontsize=13, y=1.01)
    fig.tight_layout()
    path = os.path.join(plots_dir, "accuracy_vs_snr_beta_sweep.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot 2: {path}")


# ── Plot 3: Rate-accuracy curve ───────────────────────────────────────────────

def plot3_rate_accuracy(pretrain, plots_dir, snr_ref=10.0):
    fig, ax = plt.subplots(figsize=(7, 5))

    for system, cmap, marker, ls in [("A", plt.cm.Blues, "o", "-"),
                                      ("B", plt.cm.Reds,  "s", "--")]:
        all_betas = sorted({b for C in pretrain.get(system, {})
                              for b in pretrain[system][C]})
        for i, beta in enumerate(all_betas):
            pts = []
            for C in sorted(pretrain.get(system, {}).keys()):
                lam_dict = pretrain[system][C].get(beta, {})
                data = next(iter(lam_dict.values()), None)
                if data is None:
                    continue
                acc = acc_at(data, snr_ref)
                if not math.isnan(acc):
                    pts.append((C_TO_BPP.get(C, C / 256), acc))
            if not pts:
                continue
            pts.sort()
            bpps, accs = zip(*pts)
            color = cmap(0.35 + 0.55 * i / max(len(all_betas) - 1, 1))
            ax.plot(bpps, accs, color=color, marker=marker, linestyle=ls,
                    linewidth=1.6, markersize=5, label=f"Sys {system} β={beta}")

    ax.set_xlabel("Rate (bpp)", fontsize=12)
    ax.set_ylabel(f"Top-1 Accuracy (%)  [SNR={snr_ref} dB]", fontsize=12)
    ax.set_title(f"Rate–Accuracy Curve  (SNR={snr_ref} dB)", fontsize=13)
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    ax.grid(True, alpha=0.25, linestyle=":")
    ax.set_xlim(0, 0.6)
    fig.tight_layout()
    path = os.path.join(plots_dir, "rate_accuracy_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot 3: {path}")


# ── Plot 4: β × SNR heatmap ───────────────────────────────────────────────────

def plot4_heatmap(pretrain, plots_dir):
    C = 128
    # Exclude -20 dB (often degenerate / noisy) and 25 (inf display) for readability
    snr_hm      = [-10, -3, 0, 1, 3, 5, 10, 20, float("inf")]
    snr_hm_lbls = ["-10", "-3", "0", "1", "3", "5", "10", "20", "∞"]
    betas_hm     = [0.001, 0.01, 0.1, 1.0]
    beta_lbls    = ["0.001", "0.01", "0.1", "1.0"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, system in zip(axes, ["A", "B"]):
        mat = np.full((len(betas_hm), len(snr_hm)), np.nan)
        for i, beta in enumerate(betas_hm):
            for j, snr in enumerate(snr_hm):
                data = pretrain.get(system, {}).get(C, {}).get(beta, {})
                row = next(iter(data.values()), {}) if data else {}
                row = row.get(snr) if isinstance(row, dict) and snr in row else None
                # Use the first lam available
                lam_data = pretrain.get(system, {}).get(C, {}).get(beta, {})
                for lam_val in lam_data:
                    r = lam_data[lam_val].get(snr)
                    if r is not None:
                        mat[i, j] = r["accuracy"] * 100
                        break

        im = ax.imshow(mat, aspect="auto", origin="lower",
                       cmap="RdYlGn", vmin=10, vmax=90)
        ax.set_xticks(range(len(snr_hm_lbls)))
        ax.set_xticklabels(snr_hm_lbls, fontsize=9)
        ax.set_yticks(range(len(beta_lbls)))
        ax.set_yticklabels(beta_lbls, fontsize=9)
        ax.set_xlabel("SNR (dB)", fontsize=11)
        ax.set_ylabel("β", fontsize=11)
        ax.set_title(f"System {system}  (C={C})", fontsize=12)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Accuracy (%)", fontsize=9)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                if not np.isnan(v):
                    tc = "white" if v < 30 or v > 75 else "black"
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                            fontsize=7, color=tc)

    fig.suptitle("Accuracy Heatmap: β × SNR  (C=128)", fontsize=13, y=1.01)
    fig.tight_layout()
    path = os.path.join(plots_dir, "beta_snr_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot 4: {path}")


# ── Plot 5: System B reconstructions ─────────────────────────────────────────

def plot5_reconstructions(plots_dir, ckpt_path=None, data_root="./data"):
    if ckpt_path is None or not os.path.isfile(ckpt_path):
        print(f"  Plot 5: skipped (pass --sys_b_ckpt to generate reconstruction grid)")
        return

    from models.vae import VAE
    from models.channel import AWGNChannel
    from models.classifier import build_classifier_B
    from models.pipeline import SystemB
    from data.cifar10 import get_cifar10_loaders

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(ckpt_path, map_location=device, weights_only=True)
    C      = ckpt.get("config", {}).get("latent_channels", 128)

    from models.vae import VAE
    vae     = VAE(latent_channels=C).to(device)
    channel = AWGNChannel().to(device)
    clf     = build_classifier_B(pretrained=False).to(device)
    pipeline = SystemB(vae, channel, clf).to(device)
    pipeline.load_state_dict(ckpt["state_dict"])
    pipeline.eval()

    _, _, test_dl = get_cifar10_loaders(data_root=data_root, batch_size=32)
    x_sample, _ = next(iter(test_dl))
    x_sample = x_sample[:3].to(device)

    snr_rows  = [float("inf"), 10.0, 1.0, -3.0, -10.0]
    snr_names = ["∞ dB", "10 dB", "1 dB", "−3 dB", "−10 dB"]
    n_ex = 3

    fig, axes = plt.subplots(len(snr_rows), n_ex * 2,
                              figsize=(n_ex * 2 * 1.9, len(snr_rows) * 1.9))

    with torch.no_grad():
        for ri, (snr_db, snr_name) in enumerate(zip(snr_rows, snr_names)):
            _, x_hat, _, _, _ = pipeline(x_sample, snr_db=snr_db)
            x_orig = x_sample.cpu().permute(0, 2, 3, 1).numpy()
            x_rec  = x_hat.cpu().permute(0, 2, 3, 1).clamp(0, 1).numpy()
            for ci in range(n_ex):
                axes[ri, ci * 2    ].imshow(x_orig[ci])
                axes[ri, ci * 2 + 1].imshow(x_rec[ci])
                for ax in axes[ri, ci * 2: ci * 2 + 2]:
                    ax.axis("off")
            axes[ri, 0].set_ylabel(snr_name, fontsize=9, rotation=0,
                                   labelpad=45, va="center")

    for ci in range(n_ex):
        axes[0, ci * 2    ].set_title(f"Original {ci+1}", fontsize=8)
        axes[0, ci * 2 + 1].set_title(f"Recon {ci+1}",   fontsize=8)

    fig.suptitle("System B: Original vs. Reconstructed at Different SNR", fontsize=11)
    fig.tight_layout()
    path = os.path.join(plots_dir, "system_B_reconstruction.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot 5: {path}")


# ── Plot 6: Ablation — pretrained vs random init ──────────────────────────────

def plot6_ablation(pretrain, nopretrain, plots_dir):
    """MOST IMPORTANT FIGURE — see design spec."""
    COLOR_PT  = "#1a5276"   # deep blue  — pretrained
    COLOR_NP  = "#922b21"   # crimson    — random init
    COLOR_GMM = "#7f8c8d"   # muted gray — GMM baseline

    C, beta, lam = 128, 0.01, 1.0
    snr_annot    = 10.0
    x_annot      = SNR_TO_X[snr_annot]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, system in zip(axes, ["A", "B"]):
        pt_data = pretrain.get(system,   {}).get(C, {}).get(beta, {}).get(lam)
        np_data = nopretrain.get(system, {}).get(C, {}).get(beta, {}).get(lam)

        y_pt = np.array(acc_series(pt_data)  if pt_data  else [float("nan")] * len(SNR_VALS))
        y_np = np.array(acc_series(np_data)  if np_data  else [float("nan")] * len(SNR_VALS))
        x    = np.array(SNR_NUMERIC)

        # GMM dashed baseline
        ax.axhline(GMM_BASELINE[system], color=COLOR_GMM, linestyle="--",
                   linewidth=1.5, alpha=0.75, zorder=1,
                   label=f"GMM baseline  ({GMM_BASELINE[system]}%)")

        # Fill between the two curves
        valid = ~(np.isnan(y_pt) | np.isnan(y_np))
        if valid.any():
            ax.fill_between(x[valid], y_pt[valid], y_np[valid],
                            alpha=0.08, color=COLOR_PT, zorder=2)

        # Main lines
        ax.plot(x, y_pt, color=COLOR_PT, marker="o", linewidth=2.2, markersize=6,
                label="Pretrained (Phase 2 init)", zorder=5)
        ax.plot(x, y_np, color=COLOR_NP, marker="o", linewidth=2.2, markersize=6,
                label="Random Init (deep JSCC baseline)", zorder=4)

        # Gap annotation at SNR=10dB
        if pt_data and np_data:
            y_pt_ref = acc_at(pt_data, snr_annot)
            y_np_ref = acc_at(np_data, snr_annot)
            if not (math.isnan(y_pt_ref) or math.isnan(y_np_ref)):
                gap  = y_pt_ref - y_np_ref
                y_mid = (y_pt_ref + y_np_ref) / 2
                ax.annotate(
                    f"gap = {gap:.1f}%",
                    xy=(x_annot, y_np_ref + 0.5),
                    xytext=(x_annot + 3.5, y_mid),
                    fontsize=9.5,
                    color=COLOR_PT,
                    fontweight="semibold",
                    arrowprops=dict(
                        arrowstyle="->",
                        color=COLOR_PT,
                        lw=1.3,
                        connectionstyle="arc3,rad=-0.25",
                    ),
                    zorder=10,
                )

        _setup_snr_xaxis(ax)
        ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11)
        ax.set_title(f"System {system}  (C={C}, β={beta})", fontsize=12)
        ax.legend(fontsize=9, loc="lower right", framealpha=0.92, edgecolor="#cccccc")
        _clean(ax)
        ax.yaxis.set_major_locator(ticker.MultipleLocator(10))

    fig.suptitle(
        "Effect of Pretraining: Phase 2 Init vs. Random Init  (Stage 3c Ablation)",
        fontsize=13, y=1.02, fontweight="bold",
    )
    fig.tight_layout()
    path = os.path.join(plots_dir, "ablation_pretrain_vs_random.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot 6: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Generate IB-ToC publication plots")
    p.add_argument("--results_dir", type=str, default="./results")
    p.add_argument("--plots_dir",   type=str, default=None,
                   help="Output directory (default: results_dir/plots)")
    p.add_argument("--sys_b_ckpt",  type=str, default=None,
                   help="System B checkpoint path for Plot 5 (reconstruction grid)")
    p.add_argument("--data_root",   type=str, default="./data")
    p.add_argument("--snr_ref",     type=float, default=10.0,
                   help="Reference SNR for rate-accuracy curve (Plot 3)")
    return p.parse_args()


def main():
    args = parse_args()
    plots_dir = args.plots_dir or os.path.join(args.results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    print("Loading eval CSVs...")
    pretrain, nopretrain = load_all_evals(args.results_dir)

    n_pt = sum(1 for s in pretrain   for c in pretrain[s]
               for b in pretrain[s][c] for l in pretrain[s][c][b])
    n_np = sum(1 for s in nopretrain for c in nopretrain[s]
               for b in nopretrain[s][c] for l in nopretrain[s][c][b])
    print(f"  Pretrained eval files:   {n_pt}")
    print(f"  No-pretrain eval files:  {n_np}")
    print()

    print("Generating plots...")
    plot1_systems(pretrain, plots_dir)
    plot2_beta_sweep(pretrain, plots_dir)
    plot3_rate_accuracy(pretrain, plots_dir, snr_ref=args.snr_ref)
    plot4_heatmap(pretrain, plots_dir)
    plot5_reconstructions(plots_dir, ckpt_path=args.sys_b_ckpt,
                          data_root=args.data_root)
    plot6_ablation(pretrain, nopretrain, plots_dir)

    print(f"\nDone. All plots saved to: {plots_dir}/")


if __name__ == "__main__":
    main()
