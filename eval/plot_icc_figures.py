"""ICC 2027 paper figures — remade from the new-dataset campaign
(EuroSAT / RESISC45 / RadioML), replacing the CIFAR-era figures.

Outputs (results/plots/):
  fig_icc_acc_vs_snr.pdf      3 panels, acc vs SNR, 3 C levels per dataset
  fig_icc_rate_accuracy.pdf   System A rate-accuracy curves (inf & -10 dB)
                              with honest System B champion points
  fig_icc_recon_eurosat.pdf   EuroSAT VAE recon grid across C
  fig_icc_systemB.pdf         System B acc vs SNR, 3 datasets, A dashed ref

Data: winner-family CSVs per dataset (one consistent recipe per panel):
  EuroSAT  kd1.0T2_snrext20   C in {4, 32, 128}
  RESISC45 kd1.0T4auxconv_mixraswa  C in {8, 32, 128}
  RadioML  kd1.0T4            C in {8, 32, 64}
"""
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11,
    "pdf.fonttype": 42,
})

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
PLOTS = os.path.join(RESULTS, "plots")
os.makedirs(PLOTS, exist_ok=True)

SNR_X = [-20, -10, -3, 0, 1, 3, 5, 10, 20, 25]   # inf plotted at 25
DS = {
    "EuroSAT": dict(dir="eurosat_kd1.0T2_snrext20", slug="eurosat",
                    Cs=[4, 32, 128], ksym=16, teacher=98.4, ndim=12288),
    "RESISC45": dict(dir="resisc45_kd1.0T4auxconv_mixraswa", slug="resisc45",
                     Cs=[8, 32, 128], ksym=64, teacher=95.1, ndim=49152),
    "RadioML": dict(dir="radioml_kd1.0T4", slug="radioml",
                    Cs=[8, 32, 64], ksym=16, teacher=95.2, ndim=2048),
}
B_DIRS = {
    "EuroSAT": ("eurosat_systemB_frzdec", "eval_B_eurosat_C128_beta0.01_lam1.0_val.csv", 128),
    "RESISC45": ("resisc45_systemB_frzdec", "eval_B_resisc45_C128_beta0.01_lam1.0_val.csv", 128),
    "RadioML": ("radioml_systemB_frzdec", "eval_B_radioml_C32_beta0.01_lam1.0_val.csv", 32),
}
COLORS = ["#4C72B0", "#DD8452", "#55A868"]


def read_curve(path):
    snr, acc = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            s = 25.0 if row["snr_db"] == "inf" else float(row["snr_db"])
            snr.append(s)
            acc.append(100 * float(row["accuracy"]))
    return snr, acc


def a_csv(name, C):
    d = DS[name]
    return os.path.join(RESULTS, "tier1", d["dir"],
                        f"eval_A_{d['slug']}_C{C}_beta0.01_val.csv")


def fig_acc_vs_snr():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=False)
    for ax, (name, d) in zip(axes, DS.items()):
        for c, C in zip(COLORS, d["Cs"]):
            snr, acc = read_curve(a_csv(name, C))
            ax.plot(snr, acc, "o-", color=c, ms=4, lw=1.8,
                    label=f"$C{{=}}{C}$ ({d['ksym']*C} sym)")
        ax.axhline(d["teacher"], ls=":", color="k", lw=1.2)
        ax.text(24.5, d["teacher"], " clean ceiling", fontsize=9,
                va="bottom", ha="right")
        ax.set_title(name)
        ax.set_xlabel("Channel SNR (dB)")
        ax.set_xticks([-20, -10, 0, 10, 20, 25])
        ax.set_xticklabels(["-20", "-10", "0", "10", "20", r"$\infty$"])
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", framealpha=0.9)
    axes[0].set_ylabel("Top-1 accuracy (val, %)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(PLOTS, f"fig_icc_acc_vs_snr.{ext}"), dpi=200,
                    bbox_inches="tight")
    plt.close(fig)


def rate_points(name, snr_key):
    """(R, acc) across every C available in the winner dir."""
    d = DS[name]
    pts = []
    for C in (4, 8, 16, 32, 64, 128):
        p = a_csv(name, C)
        if not os.path.isfile(p):
            continue
        snr, acc = read_curve(p)
        idx = snr.index(snr_key)
        pts.append((d["ksym"] * C / d["ndim"], acc[idx]))
    return zip(*sorted(pts))


def fig_rate_accuracy():
    """Single panel: accuracy vs bandwidth ratio at -10 dB, with honest
    System B points."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for c, name in zip(COLORS, DS):
        R, acc = rate_points(name, -10.0)
        ax.semilogx(R, acc, "o-", color=c, ms=5, lw=1.8, label=name)
    for c, name in zip(COLORS, DS):
        bdir, bcsv, bC = B_DIRS[name]
        snr, acc = read_curve(os.path.join(RESULTS, "tier1", bdir, bcsv))
        Rb = DS[name]["ksym"] * bC / DS[name]["ndim"]
        ax.plot(Rb, acc[snr.index(-10.0)], "s", color=c, ms=9,
                mfc="none", mew=2)
    ax.plot([], [], "s", color="gray", ms=9, mfc="none", mew=2,
            label="System B (honest)")
    ax.set_title(r"$-10$ dB channel SNR")
    ax.set_xlabel(r"Bandwidth ratio $R = k/n$")
    ax.set_ylabel("Top-1 accuracy (val, %)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower left", framealpha=0.9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(PLOTS, f"fig_icc_rate_accuracy.{ext}"),
                    dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_acc_vs_C_m3db():
    """One combined graph: accuracy vs bottleneck width C at -3 dB channel
    SNR, three C levels per dataset."""
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for c, (name, d) in zip(COLORS, DS.items()):
        Cs, accs = [], []
        for C in d["Cs"]:
            snr, acc = read_curve(a_csv(name, C))
            Cs.append(C)
            accs.append(acc[snr.index(-3.0)])
        ax.semilogx(Cs, accs, "o-", color=c, ms=6, lw=1.8, base=2,
                    label=name)
        ax.axhline(d["teacher"], ls=":", color=c, lw=1.0, alpha=0.6)
    ax.set_xticks([4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(["4", "8", "16", "32", "64", "128"])
    ax.set_title("Accuracy vs. bottleneck width at $-3$ dB channel SNR")
    ax.set_xlabel(r"Bottleneck width $C$")
    ax.set_ylabel("Top-1 accuracy (val, %)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower right", framealpha=0.9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(PLOTS, f"fig_icc_acc_vs_C_m3db.{ext}"),
                    dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_systemB():
    """System A vs System B, all four datasets with B results (CIFAR-10's B
    is the legacy jointly-trained run — caveat in caption)."""
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    entries = list(zip(COLORS, DS.keys())) + [("#8172B3", "CIFAR-10")]
    for c, name in entries:
        if name == "CIFAR-10":
            bpath = os.path.join(RESULTS, "eval_B_C128_beta0.01_lam1.0_val.csv")
            apath = os.path.join(RESULTS, "tier1", "kd1.0T4_snrext20",
                                 "eval_A_C128_beta0.01_val.csv")
            bC = 128
        else:
            bdir, bcsv, bC = B_DIRS[name]
            bpath = os.path.join(RESULTS, "tier1", bdir, bcsv)
            Ca = 128 if name != "RadioML" else 32
            apath = a_csv(name, Ca)
        snr, acc = read_curve(bpath)
        ax.plot(snr, acc, "s-", color=c, ms=4, lw=1.8,
                label=f"{name} B ($C{{=}}{bC}$)")
        asnr, aacc = read_curve(apath)
        ax.plot(asnr, aacc, "--", color=c, lw=1.2, alpha=0.7)
    ax.plot([], [], "--", color="gray", lw=1.2, label="System A (ref)")
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("Top-1 accuracy (val, %)")
    ax.set_xticks([-20, -10, 0, 10, 20, 25])
    ax.set_xticklabels(["-20", "-10", "0", "10", "20", r"$\infty$"])
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(PLOTS, f"fig_icc_systemB.{ext}"), dpi=200,
                    bbox_inches="tight")
    plt.close(fig)


def fig_recon_eurosat():
    import torch
    from data.registry import get_loaders
    from models.vae import VAE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    _, val_dl, _ = get_loaders("eurosat", data_root="./data", batch_size=8,
                               num_workers=0)
    x, _ = next(iter(val_dl))
    x = x[:6].to(device)
    Cs = [4, 16, 64, 128]
    rows = [x.cpu()]
    for C in Cs:
        vae = VAE(latent_channels=C).to(device).eval()
        state = torch.load(f"checkpoints/vae_eurosat_C{C}_pretrained.pt",
                           map_location=device, weights_only=True)
        vae.load_state_dict(state["state_dict"])
        with torch.no_grad():
            x_hat, _, _ = vae(x)
        rows.append(x_hat.cpu())

    fig, axes = plt.subplots(len(rows), 6, figsize=(7.6, 1.32 * len(rows)))
    labels = ["Original"] + [f"$C{{=}}{C}$" for C in Cs]
    for r, (row, lab) in enumerate(zip(rows, labels)):
        for i in range(6):
            axes[r, i].imshow(row[i].permute(1, 2, 0).clamp(0, 1))
            axes[r, i].axis("off")
        axes[r, 0].set_ylabel(lab)
        axes[r, 0].axis("on")
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        for spine in axes[r, 0].spines.values():
            spine.set_visible(False)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(PLOTS, f"fig_icc_recon_eurosat.{ext}"),
                    dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_acc_vs_snr()
    fig_acc_vs_C_m3db()
    fig_rate_accuracy()
    fig_systemB()
    fig_recon_eurosat()
    print("ICC figures written to results/plots/fig_icc_*.{pdf,png}")
