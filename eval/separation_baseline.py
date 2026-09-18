"""Separation (reconstruct-first digital) baseline vs the task-oriented latent.

The canonical deep-JSCC comparison: source codec (JPEG / WebP) + an IDEALIZED
capacity-achieving channel code vs our k = C*H_z*W_z REAL channel symbols. The
digital chain is granted Shannon-limit transmission: pairing real coefficients
as I/Q, k real uses form k/2 complex symbols with Es/N0 numerically equal to
our per-real-symbol SNR gamma, so the chain moves log2(1+gamma) bits per
COMPLEX use = 0.5*log2(1+gamma) bits per real use, error-free. A source
compressed to B bits costs k_digital = 2B / log2(1+gamma) real symbols; below
the codec's minimum emittable size the chain cannot transmit an image at all.

For each dataset's val split:
  1. encode every image at a ladder of codec qualities (in-memory, PIL),
     recording bytes; decode and classify the reconstruction with the FROZEN
     clean teacher (the strongest classifier available — no strawman).
  2. write CSV: codec, quality, avg_bits, min_bits, accuracy.
  3. print the symbol cost of each (codec, quality) point at the paper's SNR
     grid, next to our operating points.

Usage:
  python3 eval/separation_baseline.py --dataset eurosat            # 64px
  python3 eval/separation_baseline.py --dataset resisc45           # 128px
Output: results/separation/<dataset>_codec_ladder.csv
"""
import argparse
import io
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.registry import get_loaders, DATASET_META  # noqa: E402
from models.classifier import build_classifier_B     # noqa: E402

SNR_GRID_DB = [-20, -10, -3, 0, 10, 20]
QUALITIES = [1, 5, 10, 20, 35, 50, 70, 85, 95]
TEACHERS = {
    "eurosat": "checkpoints/resnet18_eurosat_teacher.pt",
    "resisc45": "checkpoints/resnet18_resisc45_teacher.pt",
    "cifar10": "checkpoints/resnet18_cifar10_cifar10_baseline.pt",
}


def tensor_to_pil(x):
    arr = (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_tensor(img):
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(TEACHERS))
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--out_dir", default="results/separation")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    meta = DATASET_META[args.dataset]
    n_cls = meta["num_classes"]

    teacher = build_classifier_B(num_classes=n_cls, pretrained=False).to(device)
    state = torch.load(TEACHERS[args.dataset], map_location=device, weights_only=True)
    teacher.load_state_dict(state["state_dict"])
    teacher.eval()

    _, val_dl, _ = get_loaders(args.dataset, data_root="./data",
                               batch_size=args.batch_size, num_workers=4)

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for codec in ("JPEG", "WEBP"):
        for q in QUALITIES:
            bits_sum = 0
            bits_min = float("inf")
            hits = n = 0
            with torch.no_grad():
                for x, y in val_dl:
                    recons = []
                    for img in x:
                        buf = io.BytesIO()
                        tensor_to_pil(img).save(buf, format=codec, quality=q)
                        nbits = buf.getbuffer().nbytes * 8
                        bits_sum += nbits
                        bits_min = min(bits_min, nbits)
                        buf.seek(0)
                        recons.append(pil_to_tensor(Image.open(buf)))
                    xr = torch.stack(recons).to(device)
                    hits += (teacher(xr).argmax(1) == y.to(device)).sum().item()
                    n += len(y)
            rows.append({"codec": codec, "quality": q,
                         "avg_bits": bits_sum / n, "min_bits": bits_min,
                         "accuracy": hits / n})
            print(f"{codec} q={q:3d}: acc={100*hits/n:6.2f}%  "
                  f"avg={bits_sum/n:9.0f} bits  min={bits_min:7.0f} bits", flush=True)

    csv_path = os.path.join(args.out_dir, f"{args.dataset}_codec_ladder.csv")
    with open(csv_path, "w") as f:
        f.write("codec,quality,avg_bits,min_bits,accuracy\n")
        for r in rows:
            f.write(f"{r['codec']},{r['quality']},{r['avg_bits']:.1f},"
                    f"{r['min_bits']:.0f},{r['accuracy']:.6f}\n")
    print(f"\nSaved {csv_path}")

    # symbol costs under capacity-achieving transmission
    print("\nReal symbols needed at capacity (2 * avg_bits / log2(1+snr)):")
    hdr = "codec q    acc% " + "".join(f"{s:>10d}dB" for s in SNR_GRID_DB)
    print(hdr)
    for r in rows:
        cells = []
        for s in SNR_GRID_DB:
            # 0.5*log2(1+gamma) bits per REAL channel use (log2(1+gamma) per
            # complex use; Es/N0 of the paired complex symbol equals gamma)
            cap = 0.5 * math.log2(1 + 10 ** (s / 10.0))
            cells.append(f"{r['avg_bits']/cap:10.0f}  ")
        print(f"{r['codec'][:4]} {r['quality']:3d} {100*r['accuracy']:5.1f} "
              + "".join(cells))


if __name__ == "__main__":
    main()
