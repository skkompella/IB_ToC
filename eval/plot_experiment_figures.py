"""Overlay figures: baseline vs experiment tags (auto-discovered).

For every C that has at least one experiment sweep in results/tier1/<tag>/,
draws baseline vs experiments accuracy-vs-SNR; plus a rate-accuracy overlay
at inf-SNR for every tag that covers >= 2 C values.

Follows the axis conventions of eval/plot_val_figures.py (inf plotted at x=25).

Usage:
    python3 eval/plot_experiment_figures.py
"""

import os
import csv
import glob
import math
import re
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SNR_ORDER = [-20.0, -10.0, -3.0, 0.0, 1.0, 3.0, 5.0, 10.0, 20.0, float("inf")]
SNR_X = {s: (25.0 if s == float("inf") else s) for s in SNR_ORDER}
XTICKS = [-20, -10, -3, 0, 5, 10, 20, 25]
XLABELS = ["-20", "-10", "-3", "0", "5", "10", "20", "∞"]
RESNET_BASELINE = 0.918
ALL_C = [4, 8, 16, 32, 64, 128]
COLORS = plt.cm.tab10.colors


def load(path):
    with open(path) as f:
        return {(float("inf") if r["snr_db"] == "inf" else float(r["snr_db"])):
                float(r["accuracy"]) for r in csv.DictReader(f)}


def sweep_path(base_dir, C, beta=0.01):
    return os.path.join(base_dir, f"eval_A_C{C}_beta{beta:g}_val.csv")


def discover(results_dir, experiments_dir):
    """-> {C: {label: {snr: acc}}} with 'baseline' first when present."""
    by_C = {}
    for C in ALL_C:
        series = {}
        bp = sweep_path(results_dir, C)
        if os.path.isfile(bp):
            series["baseline"] = load(bp)
        if os.path.isdir(experiments_dir):
            for tag in sorted(os.listdir(experiments_dir)):
                ep = sweep_path(os.path.join(experiments_dir, tag), C)
                if os.path.isfile(ep):
                    series[tag] = load(ep)
        if len(series) > 1:  # baseline alone is already covered by paper figures
            by_C[C] = series
    return by_C


def plot_acc_vs_snr(C, series, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    tag_i = 0
    for label, acc in series.items():
        xs = [SNR_X[s] for s in SNR_ORDER if s in acc]
        ys = [acc[s] * 100 for s in SNR_ORDER if s in acc]
        if label == "baseline":
            ax.plot(xs, ys, "o-", color="black", linewidth=2, label="baseline", zorder=3)
        else:
            ax.plot(xs, ys, "s--", color=COLORS[tag_i % len(COLORS)], label=label)
            tag_i += 1
    ax.axhline(RESNET_BASELINE * 100, color="black", linestyle=":", linewidth=1,
               label="ResNet-18 clean (91.8)")
    ax.set_xticks(XTICKS)
    ax.set_xticklabels(XLABELS)
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title(f"System A — C={C}: baseline vs experiments (val)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    out = os.path.join(out_dir, f"fig_acc_vs_snr_C{C}_experiments.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_rate_accuracy(by_C, out_dir):
    """inf-SNR accuracy vs bpp per tag (only tags with >=2 C points)."""
    curves = {}
    for C, series in by_C.items():
        for label, acc in series.items():
            if float("inf") in acc:
                curves.setdefault(label, {})[C] = acc[float("inf")] * 100
    curves = {k: v for k, v in curves.items() if k == "baseline" or len(v) >= 2}
    if len(curves) < 2:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    tag_i = 0
    for label, pts in curves.items():
        Cs = sorted(pts)
        bpps = [C * 16 / 4096 for C in Cs]
        ys = [pts[C] for C in Cs]
        if label == "baseline":
            ax.plot(bpps, ys, "o-", color="black", linewidth=2, label="baseline", zorder=3)
        else:
            ax.plot(bpps, ys, "s--", color=COLORS[tag_i % len(COLORS)], label=label)
            tag_i += 1
    ax.axhline(RESNET_BASELINE * 100, color="black", linestyle=":", linewidth=1,
               label="ResNet-18 clean (91.8)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Rate (bpp)")
    ax.set_ylabel("Top-1 accuracy (%) at ∞ SNR")
    ax.set_title("Rate–accuracy: baseline vs experiments (val)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    out = os.path.join(out_dir, "fig_rate_accuracy_experiments.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    p = argparse.ArgumentParser(description="Baseline-vs-experiments overlay figures")
    p.add_argument("--results_dir", default="./results")
    p.add_argument("--experiments_dir", default="./results/tier1")
    p.add_argument("--out_dir", default="./results/plots")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    by_C = discover(args.results_dir, args.experiments_dir)
    if not by_C:
        print("No experiment sweeps found — nothing to plot.")
        return
    for C, series in sorted(by_C.items()):
        out = plot_acc_vs_snr(C, series, args.out_dir)
        print(f"C={C}: {len(series) - ('baseline' in series)} experiment series -> {out}")
    ra = plot_rate_accuracy(by_C, args.out_dir)
    if ra:
        print(f"rate-accuracy overlay -> {ra}")


if __name__ == "__main__":
    main()
