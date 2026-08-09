#!/usr/bin/env python3
"""Generate the four requested VAL-split publication figures:

  fig_rate_accuracy_systemA.png  - acc vs bpp at inf-SNR, System A across C
  fig_rate_accuracy_systemB.png  - acc vs bpp at inf-SNR, System B across C
  fig_acc_vs_snr_systemA.png     - acc vs SNR, all System A C-runs + JFS + ResNet baseline
  fig_acc_vs_snr_systemB.png     - acc vs SNR, all System B C-runs + JFS + ResNet baseline

All accuracy numbers are VALIDATION-split.  ResNet-18 upper bound (clean image,
no bottleneck, no channel) is drawn as a horizontal reference line.
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 17,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
})

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
PLOTS = os.path.join(RESULTS, "plots")
os.makedirs(PLOTS, exist_ok=True)

# Numeric x positions for SNR (inf -> 25 for a finite tick)
SNR_ORDER = [-20, -10, -3, 0, 1, 3, 5, 10, 20, float("inf")]
SNR_X = {-20: -20, -10: -10, -3: -3, 0: 0, 1: 1, 3: 3, 5: 5, 10: 10, 20: 20, float("inf"): 25}

RESNET_BASELINE = 0.918  # clean-CIFAR ResNet-18 upper bound (no bottleneck, no channel)


def load(path):
    """Return dict snr(float)->accuracy(float)."""
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            s = row["snr_db"].strip()
            snr = float("inf") if s == "inf" else float(s)
            out[snr] = float(row["accuracy"])
    return out


def series(d):
    xs, ys = [], []
    for s in SNR_ORDER:
        if s in d:
            xs.append(SNR_X[s])
            ys.append(d[s] * 100.0)
    return xs, ys


def p(name):
    return os.path.join(RESULTS, name)


# ----------------------------------------------------------------------------
# System A runs (two-stage beta-shock, beta=0.01, val) across C
A_RUNS = [
    ("C=4",   "eval_A_C4_beta0.01_val.csv",   0.015625),
    ("C=8",   "eval_A_C8_beta0.01_val.csv",   0.03125),
    ("C=16",  "eval_A_C16_beta0.01_val.csv",  0.0625),
    ("C=32",  "eval_A_C32_beta0.01_val.csv",  0.125),
    ("C=64",  "eval_A_C64_beta0.01_val.csv",  0.25),
    ("C=128", "eval_A_C128_beta0.01_val.csv", 0.5),
]
JFS = ("JFS (scratch, C=128)", "eval_A_JFS_C128_beta0.01_val.csv", 0.5)

# System B C=16/32/64 were run on a larger GPU; only 5 SNR points were reported
# (val accuracy %, SNR = -20,-10,-3,0,inf). Stored inline as snr->percent.
SYSB_INLINE = {
    16: {-20: 37.9, -10: 87.7, -3: 88.6, 0: 89.2, float("inf"): 89.4},
    32: {-20: 43.7, -10: 87.9, -3: 88.5, 0: 89.1, float("inf"): 89.2},
    64: {-20: 52.9, -10: 87.4, -3: 88.3, 0: 88.7, float("inf"): 89.3},
}

# System B runs (untrained-ResNet / randclf winner, val) across C.
# source is either a CSV filename (str) or an inline snr->percent dict.
B_RUNS = [
    ("C=4",   "eval_B_C4_beta0.01_lam1.0_nopretrain_val.csv",   0.015625),
    ("C=8",   "eval_B_C8_beta0.01_lam1.0_nopretrain_val.csv",   0.03125),
    ("C=16",  SYSB_INLINE[16],                                  0.0625),
    ("C=32",  SYSB_INLINE[32],                                  0.125),
    ("C=64",  SYSB_INLINE[64],                                  0.25),
    ("C=128", "eval_B_C128_beta0.01_lam1.0_nopretrain_val.csv", 0.5),
]


def pct_dict(source):
    """Return {snr(float): accuracy_percent} from a CSV filename or inline dict."""
    if isinstance(source, dict):
        return dict(source)
    return {s: a * 100.0 for s, a in load(p(source)).items()}


def pct_series(source):
    d = pct_dict(source)
    xs, ys = [], []
    for s in SNR_ORDER:
        if s in d:
            xs.append(SNR_X[s])
            ys.append(d[s])
    return xs, ys

XTICKS = [-20, -10, -3, 0, 5, 10, 20, 25]
XLABELS = ["-20", "-10", "-3", "0", "5", "10", "20", "∞"]


def acc_vs_snr(runs, jfs, title, outname):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    cmap = plt.cm.viridis
    n = len(runs)
    for i, (lab, src, _) in enumerate(runs):
        xs, ys = pct_series(src)
        ax.plot(xs, ys, marker="o", ms=4, lw=1.8,
                color=cmap(i / max(1, n - 1)), label=lab)
    # JFS reference
    dj = load(p(jfs[1]))
    xs, ys = series(dj)
    ax.plot(xs, ys, marker="s", ms=5, lw=2.0, ls="--", color="crimson", label=jfs[0])
    # ResNet upper bound
    ax.axhline(RESNET_BASELINE * 100, ls=":", lw=1.8, color="black",
               label=f"ResNet-18 upper bound ({RESNET_BASELINE*100:.1f}%)")

    ax.set_xticks(XTICKS)
    ax.set_xticklabels(XLABELS)
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("Top-1 accuracy (val, %)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12, ncol=2, loc="lower right")
    ax.set_ylim(10, 95)
    fig.tight_layout()
    path = os.path.join(PLOTS, outname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def rate_accuracy(runs, title, outname, extra=None):
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    bpps, accs, labs = [], [], []
    for lab, fn, bpp in runs:
        d = load(p(fn))
        bpps.append(bpp)
        accs.append(d[float("inf")] * 100.0)
        labs.append(lab)
    ax.plot(bpps, accs, marker="o", ms=7, lw=2.0, color="navy",
            label="Two-stage sweep")
    for x, y, lab in zip(bpps, accs, labs):
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(6, -10), fontsize=8)
    # Optional standalone reference point (e.g. JFS), not joined to the sweep line
    if extra is not None:
        lab, fn, bpp = extra
        ya = load(p(fn))[float("inf")] * 100.0
        ax.plot([bpp], [ya], marker="*", ms=15, color="crimson", ls="none", label=lab)
        ax.annotate(lab, (bpp, ya), textcoords="offset points", xytext=(-10, 8), fontsize=8)
    ax.axhline(RESNET_BASELINE * 100, ls=":", lw=1.8, color="black",
               label=f"ResNet-18 upper bound ({RESNET_BASELINE*100:.1f}%)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Rate (bpp = C×16/4096)")
    ax.set_ylabel("Top-1 accuracy (val, %, ∞-SNR)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    path = os.path.join(PLOTS, outname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def rate_accuracy_combined(a_runs, b_runs, title, outname, jfs=None):
    """Single rate–accuracy figure overlaying System A and System B (∞-SNR, val)."""
    fig, ax = plt.subplots(figsize=(7.0, 4.8))

    def curve(runs, color, marker, label):
        bpps, accs = [], []
        for lab, src, bpp in runs:
            bpps.append(bpp)
            accs.append(pct_dict(src)[float("inf")])
        ax.plot(bpps, accs, marker=marker, ms=7, lw=2.0, color=color, label=label)
        return bpps, accs

    curve(a_runs, "navy", "o", "System A (compressed classifier)")
    curve(b_runs, "darkorange", "s", "System B (reconstruct-then-classify)")

    if jfs is not None:
        lab, src, bpp = jfs
        ya = pct_dict(src)[float("inf")]
        ax.plot([bpp], [ya], marker="*", ms=16, color="crimson", ls="none", label=lab)

    ax.axhline(RESNET_BASELINE * 100, ls=":", lw=1.8, color="black",
               label=f"ResNet-18 upper bound ({RESNET_BASELINE*100:.1f}%)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Rate (bpp = C×16/4096)")
    ax.set_ylabel("Top-1 accuracy (val, %, ∞-SNR)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=12, loc="upper right")
    # annotate C at each x position (shared by both systems)
    for _, _, bpp in a_runs:
        C = int(round(bpp * 4096 / 16))
        ax.annotate(f"C={C}", (bpp, ax.get_ylim()[0]),
                    textcoords="offset points", xytext=(0, 3),
                    ha="center", va="bottom", fontsize=11, color="gray")
    fig.tight_layout()
    path = os.path.join(PLOTS, outname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    acc_vs_snr(A_RUNS, JFS,
               "System A (compressed classifier) — accuracy vs SNR",
               "fig_acc_vs_snr_systemA.png")
    acc_vs_snr(B_RUNS, JFS,
               "System B (reconstruct-then-classify) — accuracy vs SNR",
               "fig_acc_vs_snr_systemB.png")
    rate_accuracy_combined(
        A_RUNS, B_RUNS,
        "Rate–accuracy: System A vs System B (∞-SNR, val)",
        "fig_rate_accuracy_combined.png",
        jfs=("JFS (scratch, C=128)", JFS[1], 0.5))
    print("done")
