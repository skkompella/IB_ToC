#!/usr/bin/env python3
"""Compatibility check for a bottleneck-library checkpoint family.

Loads every requested C for a tag/template, runs one random batch through
LinkAdaptiveSystem.infer at inf SNR, and reports symbols/bpp/latency — the
one-command verification that a new checkpoint family (e.g. the KD sweep) is
a drop-in replacement for the link-adaptive runtime.

Usage:
    python3 runtime/check_library.py --ckpt_tag kd1.0T4
    python3 runtime/check_library.py --ckpt_tag kd1.0T4 --Cs 4 128 --device cpu
"""
import argparse
import os
import sys
import time

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from runtime.link_adaptive import (  # noqa: E402
    LinkStateMonitor, BottleneckLibrary, LinkAdaptiveSystem, SUPPORTED_C,
)


def main():
    p = argparse.ArgumentParser(description="Bottleneck library compatibility check")
    p.add_argument("--ckpt_tag", default="jfsparity_betashock")
    p.add_argument("--ckpt_template", default=None,
                   help="overrides --ckpt_tag; must contain a {C} placeholder")
    p.add_argument("--ckpt_dir", default=os.path.join(_ROOT, "checkpoints"))
    p.add_argument("--Cs", type=int, nargs="+", default=list(SUPPORTED_C))
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    template = args.ckpt_template or (
        f"joint_nohead_A_C{{C}}_beta0.01_conv_se_gap_{args.ckpt_tag}.pt")
    library = BottleneckLibrary(args.ckpt_dir, device, ckpt_template=template)
    system = LinkAdaptiveSystem(library, LinkStateMonitor())

    torch.manual_seed(42)
    x = torch.rand(args.batch_size, 3, 64, 64)

    print(f"template: {template}\ndevice: {device}\n")
    print(f"{'C':>4} | {'symbols':>7} | {'bpp':>7} | {'load+infer':>10} | status")
    print("-" * 55)
    failures = 0
    for C in args.Cs:
        budget = C * 16
        t0 = time.perf_counter()
        try:
            out = system.infer(x, budget, snr_db=float("inf"))
            dt = time.perf_counter() - t0
            assert out["feasible"] and out["C"] == C, f"selected C={out['C']}"
            assert out["labels"].shape == (args.batch_size,)
            print(f"{C:>4} | {out['symbols_used']:>7} | {out['bpp']:>7.4f} | "
                  f"{dt:>9.2f}s | OK")
        except Exception as e:
            failures += 1
            print(f"{C:>4} | {budget:>7} | {'-':>7} | {'-':>10} | FAIL: {e}")

    print(f"\n{len(args.Cs) - failures}/{len(args.Cs)} loaded; "
          f"cached: {sorted(library.loaded())}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
