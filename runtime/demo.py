#!/usr/bin/env python3
"""Demo CLI for the link-adaptive System-A runtime.

Examples
--------
Single budget:
    python3 runtime/demo.py --mode single --B_avail 2048 --snr_db inf --split val

Budget sweep (demonstrates on-the-fly adaptation):
    python3 runtime/demo.py --mode sweep --snr_db inf --split val \\
        --B_avail_list 64 128 256 512 1024 2048
"""
import argparse
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from runtime.link_adaptive import (  # noqa: E402
    LinkStateMonitor, BottleneckLibrary, LinkAdaptiveSystem, SUPPORTED_C,
    default_ckpt_template,
)
from data.cifar10 import get_cifar10_loaders  # noqa: E402


def parse_snr(s):
    """Parse an SNR string; accepts 'inf'/'-inf' as well as numbers."""
    return float(s)


def build_args():
    p = argparse.ArgumentParser(description="Link-adaptive System-A demo")
    p.add_argument("--mode", choices=["single", "sweep"], default="sweep")
    p.add_argument("--B_avail", type=int, default=2048,
                   help="bandwidth budget (channel symbols) for single mode")
    p.add_argument("--B_avail_list", type=int, nargs="+",
                   default=[64, 128, 256, 512, 1024, 2048],
                   help="budgets to sweep")
    p.add_argument("--snr_db", type=parse_snr, default=float("inf"),
                   help="channel SNR in dB ('inf' for perfect channel)")
    p.add_argument("--split", choices=["test", "val"], default="val")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--ckpt_dir",
                   default=os.path.join(_ROOT, "checkpoints"))
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_batches", type=int, default=None,
                   help="cap batches per evaluation (None = full split)")
    p.add_argument("--on_infeasible", choices=["error", "none"], default="none")
    p.add_argument("--ckpt_tag", default="jfsparity_betashock",
                   help="run tag of the checkpoint family to load, e.g. "
                        "'kd1.0T4' to use the KD-trained bottleneck library.")
    p.add_argument("--ckpt_template", default=None,
                   help="full checkpoint filename template with a {C} "
                        "placeholder; overrides --ckpt_tag when given.")
    return p.parse_args()


def get_loader(args):
    train_dl, val_dl, test_dl = get_cifar10_loaders(
        data_root=args.data_root, batch_size=args.batch_size,
        num_workers=args.num_workers)
    return {"val": val_dl, "test": test_dl}[args.split]


@torch.no_grad()
def evaluate_at(system, loader, B_avail, snr_db, device, max_batches=None):
    """Accumulate top-1 accuracy over the loader at a fixed budget/SNR.

    Returns (C, bpp, acc, n, snr_used). If the budget is infeasible, returns
    (None, None, None, 0, None).
    """
    correct = 0
    n = 0
    C = bpp = snr_used = None
    for bi, (x, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        y = y.to(device)
        out = system.infer(x, B_avail, snr_db=snr_db)
        if not out["feasible"]:
            return None, None, None, 0, None
        C, bpp, snr_used = out["C"], out["bpp"], out["snr_used"]
        correct += int((out["labels"] == y).sum().item())
        n += y.numel()
    acc = (correct / n) if n else None
    return C, bpp, acc, n, snr_used


def fmt_snr(s):
    return "inf" if s == float("inf") else f"{s:g}"


def main():
    args = build_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    loader = get_loader(args)
    monitor = LinkStateMonitor(supported_C=SUPPORTED_C,
                               on_infeasible=args.on_infeasible)
    ckpt_template = args.ckpt_template or default_ckpt_template(args.ckpt_tag)
    library = BottleneckLibrary(args.ckpt_dir, device, ckpt_template=ckpt_template)
    system = LinkAdaptiveSystem(library, monitor)

    print(f"device={device}  split={args.split}  snr_db={fmt_snr(args.snr_db)}  "
          f"ckpt_template={ckpt_template}")

    if args.mode == "single":
        C, bpp, acc, n, snr = evaluate_at(
            system, loader, args.B_avail, args.snr_db, device,
            max_batches=args.max_batches)
        if C is None:
            print(f"B_avail={args.B_avail}: INFEASIBLE "
                  f"(min {min(SUPPORTED_C) * 16} symbols required)")
        else:
            print(f"B_avail={args.B_avail} -> C={C}, bpp={bpp:.4f}, "
                  f"snr={fmt_snr(snr)}, acc={acc * 100:.2f}% (n={n})")
        return

    # sweep
    print(f"{'B_avail':>8} | {'C':>4} | {'bpp':>7} | {'acc(%)':>7}")
    print("-" * 34)
    for B in args.B_avail_list:
        C, bpp, acc, n, snr = evaluate_at(
            system, loader, B, args.snr_db, device,
            max_batches=args.max_batches)
        if C is None:
            print(f"{B:>8} | {'-':>4} | {'-':>7} | {'infeasible':>7}")
        else:
            print(f"{B:>8} | {C:>4} | {bpp:>7.4f} | {acc * 100:>7.2f}")
    print(f"\nloaded bottlenecks (lazy): {sorted(library.loaded())}")


if __name__ == "__main__":
    main()
