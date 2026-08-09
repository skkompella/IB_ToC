"""Rate-accuracy curve generation (Phase 3).

Loads all eval_*.csv files from results/ and generates:
  - Rate-accuracy curve (bpp vs accuracy at fixed SNR)
  - Summary table: C, β, bpp, accuracy at SNR=10, 0, -3 dB

bpp = C × 4 × 4 / (64 × 64) = C / 256
  C=16  → 0.0625 bpp
  C=32  → 0.125  bpp
  C=64  → 0.25   bpp
  C=128 → 0.5    bpp

Usage:
    python eval/rate_accuracy.py
    python eval/rate_accuracy.py --results_dir ./results --snr_ref 10
"""

import os
import sys
import csv
import re
import argparse
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


SNR_REFS = [10, 0, -3]   # dB values to include in summary table
C_TO_BPP = {16: 0.0625, 32: 0.125, 64: 0.25, 128: 0.5}


def parse_args():
    p = argparse.ArgumentParser(description="Rate-accuracy curves from eval CSVs")
    p.add_argument("--results_dir", type=str, default="./results")
    p.add_argument("--snr_ref", type=float, default=10.0,
                   help="SNR at which to read accuracy for rate-accuracy curve")
    p.add_argument("--no_plot", action="store_true", help="Print table only, skip plotting")
    return p.parse_args()


def load_pipeline_csv(path: str) -> dict:
    """Load an eval_*.csv file. Returns dict keyed by snr_db string."""
    data = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            data[row["snr_db"]] = {
                "accuracy": float(row["accuracy"]),
                "psnr":     float(row["psnr"]),
                "ssim":     float(row["ssim"]),
                "bpp_kl":   float(row["bpp_kl"]),
                "bpp_dim":  float(row["bpp_dim"]),
            }
    return data


def parse_filename(fname: str):
    """Extract (system, C, beta, lam) from eval_{system}_C{C}_beta{beta}[_lam{lam}].csv."""
    base = os.path.basename(fname).replace(".csv", "")
    # e.g. eval_A_C128_beta0.01 or eval_B_C128_beta0.01_lam1.0
    m = re.match(
        r"eval_([AB])_C(\d+)_beta([0-9.]+)(?:_lam([0-9.]+))?", base
    )
    if m is None:
        return None
    system = m.group(1)
    C      = int(m.group(2))
    beta   = float(m.group(3))
    lam    = float(m.group(4)) if m.group(4) is not None else 1.0
    return system, C, beta, lam


def snr_key(snr_db: float) -> str:
    """Convert float SNR to the string key used in CSV."""
    return "inf" if snr_db == float("inf") else str(snr_db)


def get_acc_at_snr(data: dict, snr_db: float) -> float:
    key = snr_key(snr_db)
    row = data.get(key)
    if row is None:
        return float("nan")
    return row["accuracy"]


def collect_results(results_dir: str):
    """Load all eval_*.csv files and return a list of record dicts."""
    pattern = os.path.join(results_dir, "eval_*.csv")
    files = sorted(glob(pattern))
    if not files:
        print(f"No eval_*.csv files found in {results_dir}")
        return []

    records = []
    for fpath in files:
        parsed = parse_filename(fpath)
        if parsed is None:
            continue
        system, C, beta, lam = parsed
        data = load_pipeline_csv(fpath)
        bpp = C_TO_BPP.get(C, C / 256)
        rec = {
            "system": system,
            "C":      C,
            "beta":   beta,
            "lam":    lam,
            "bpp":    bpp,
            "data":   data,
            "path":   fpath,
        }
        for snr in SNR_REFS:
            rec[f"acc_{snr}dB"] = get_acc_at_snr(data, float(snr)) * 100
        records.append(rec)
    return records


def print_summary(records):
    """Print a formatted summary table."""
    snr_cols = [f"acc@{s}dB" for s in SNR_REFS]
    header = f"{'Sys':>4} {'C':>4} {'β':>6} {'λ':>5} {'bpp':>6}  " + "  ".join(f"{c:>10}" for c in snr_cols)
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    for r in sorted(records, key=lambda x: (x["system"], x["C"], x["beta"], x["lam"])):
        row = (
            f"{r['system']:>4} {r['C']:>4} {r['beta']:>6.3f} {r['lam']:>5.1f} {r['bpp']:>6.4f}  "
        )
        for snr in SNR_REFS:
            val = r[f"acc_{snr}dB"]
            row += f"{val:>9.1f}%  "
        print(row)
    print("=" * len(header) + "\n")


def plot_rate_accuracy(records, snr_ref: float, save_path: str):
    """Plot bpp vs accuracy at a fixed SNR, overlaying System A and B."""
    snr_key_str = snr_key(snr_ref)

    fig, ax = plt.subplots(figsize=(7, 5))

    markers = {"A": "o", "B": "s"}
    colors_A = plt.cm.Blues
    colors_B = plt.cm.Reds

    # Collect unique betas per system
    betas_A = sorted({r["beta"] for r in records if r["system"] == "A"})
    betas_B = sorted({r["beta"] for r in records if r["system"] == "B" and r["lam"] == 1.0})

    for i, beta in enumerate(betas_A):
        pts = [(r["bpp"], get_acc_at_snr(r["data"], snr_ref) * 100)
               for r in records if r["system"] == "A" and r["beta"] == beta]
        if not pts:
            continue
        pts.sort()
        bpps, accs = zip(*pts)
        color = colors_A(0.4 + 0.5 * i / max(len(betas_A) - 1, 1))
        ax.plot(bpps, accs, marker="o", color=color, label=f"Sys A β={beta}", linewidth=1.5)

    for i, beta in enumerate(betas_B):
        pts = [(r["bpp"], get_acc_at_snr(r["data"], snr_ref) * 100)
               for r in records if r["system"] == "B" and r["beta"] == beta and r["lam"] == 1.0]
        if not pts:
            continue
        pts.sort()
        bpps, accs = zip(*pts)
        color = colors_B(0.4 + 0.5 * i / max(len(betas_B) - 1, 1))
        ax.plot(bpps, accs, marker="s", color=color, label=f"Sys B β={beta}", linewidth=1.5,
                linestyle="--")

    ax.set_xlabel("bpp (latent dim / image dim)", fontsize=12)
    ax.set_ylabel(f"Top-1 Accuracy (%)  [SNR = {snr_ref} dB]", fontsize=12)
    ax.set_title(f"Rate–Accuracy Curve @ SNR={snr_ref} dB", fontsize=13)
    ax.legend(fontsize=9, ncol=2, loc="lower right")
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.grid(True, alpha=0.3, linestyle=":")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved rate-accuracy plot: {save_path}")


def main():
    args = parse_args()
    records = collect_results(args.results_dir)

    if not records:
        return

    print_summary(records)

    if not args.no_plot:
        save_path = os.path.join(args.results_dir, "rate_accuracy_curve.png")
        plot_rate_accuracy(records, snr_ref=args.snr_ref, save_path=save_path)


if __name__ == "__main__":
    main()
