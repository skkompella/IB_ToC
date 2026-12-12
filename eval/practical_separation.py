"""Practical separated-stack simulation: adaptive WebP source coding +
DVB-S2X ACM channel coding vs the task-oriented latent, at MATCHED symbol
budgets.

Channel model (standard threshold model for LDPC MODCODs): each DVB-S2(X)
MODCOD delivers its spectral efficiency eta [bits per complex symbol]
quasi-error-free above its ideal Es/N0 threshold and nothing below it; ACM
selects the highest-eta MODCOD whose threshold <= channel SNR (Es/N0 equals
this repo's per-real-symbol SNR convention numerically). Thresholds/eta from
ETSI EN 302 307-1/-2 (approximate ideal-AWGN values; VL-SNR set included,
floor -9.9 dB).

Source model (generous to the baseline): per-image adaptive WebP -- for the
bit budget B = (k/2) * eta, each image independently uses the highest quality
in {1..95, lossless} that fits in B. If nothing fits, or no MODCOD closes,
the image is not delivered and the classifier outputs chance.

Usage: python3 eval/practical_separation.py --dataset eurosat --budget 2048
Output: accuracy vs SNR row + per-SNR MODCOD/quality stats;
        CSV results/separation/<ds>_practical_b<budget>.csv
"""
import argparse
import io
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.registry import get_loaders, DATASET_META  # noqa: E402
from models.classifier import build_classifier_B     # noqa: E402

# (name, Es/N0 threshold dB, eta bits/complex symbol) — EN 302 307-1/-2
MODCODS = [
    ("BPSK-S 1/5 (VL)",  -9.9, 0.10),
    ("BPSK-S 11/45 (VL)", -8.0, 0.12),
    ("BPSK 1/5 (VL)",    -6.8, 0.20),
    ("BPSK 11/45 (VL)",  -5.0, 0.24),
    ("BPSK 1/3 (VL)",    -3.9, 0.33),
    ("QPSK 1/4",         -2.35, 0.49),
    ("QPSK 1/3",         -1.24, 0.66),
    ("QPSK 2/5",         -0.30, 0.79),
    ("QPSK 1/2",          1.00, 0.99),
    ("QPSK 3/5",          2.23, 1.19),
    ("QPSK 2/3",          3.10, 1.32),
    ("QPSK 3/4",          4.03, 1.49),
    ("8PSK 3/5",          5.50, 1.78),
    ("8PSK 2/3",          6.62, 1.98),
    ("8PSK 3/4",          7.91, 2.23),
    ("16APSK 2/3",        8.97, 2.64),
    ("16APSK 3/4",       10.21, 2.97),
    ("16APSK 5/6",       11.03, 3.30),
    ("32APSK 3/4",       12.73, 3.70),
    ("32APSK 5/6",       14.28, 4.12),
    ("64APSK 4/5",       17.73, 4.74),
    ("256APSK 3/4",      19.57, 5.90),
]
QUALITIES = [1, 5, 10, 20, 35, 50, 70, 85, 95, "lossless"]
SNRS = [-20, -10, -3, 0, 1, 3, 5, 10, 20]
TEACHERS = {"eurosat": "checkpoints/resnet18_eurosat_teacher.pt",
            "resisc45": "checkpoints/resnet18_resisc45_teacher.pt"}


def pick_modcod(snr_db):
    ok = [(n, th, e) for n, th, e in MODCODS if th <= snr_db]
    return max(ok, key=lambda x: x[2]) if ok else None


def t2p(x):
    return Image.fromarray(
        (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def p2t(img):
    return torch.from_numpy(
        np.asarray(img.convert("RGB"), dtype=np.float32) / 255.).permute(2, 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(TEACHERS))
    p.add_argument("--budget", type=int, required=True,
                   help="real channel symbols per image (ours: k=16C or 64C)")
    p.add_argument("--n_images", type=int, default=1024)
    p.add_argument("--split", choices=["val", "test"], default="val",
                   help="evaluation split; test CSVs get a _test suffix")
    p.add_argument("--channel", choices=["dvbs2x", "capacity"], default="dvbs2x",
                   help="dvbs2x: ACM MODCOD threshold model; capacity: ideal "
                        "code at 0.5*log2(1+snr) bits per real channel use")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    n_cls = DATASET_META[args.dataset]["num_classes"]
    teacher = build_classifier_B(num_classes=n_cls, pretrained=False).to(device)
    st = torch.load(TEACHERS[args.dataset], map_location=device, weights_only=True)
    teacher.load_state_dict(st["state_dict"])
    teacher.eval()

    _, val_dl, test_dl = get_loaders(args.dataset, data_root="./data",
                                     batch_size=64, num_workers=0)
    eval_dl = val_dl if args.split == "val" else test_dl

    # Pass 1: encode every image at the full quality ladder once.
    encs, labels = [], []
    n = 0
    for x, y in eval_dl:
        for img, yi in zip(x, y):
            pil = t2p(img)
            row = []
            for q in QUALITIES:
                b = io.BytesIO()
                if q == "lossless":
                    pil.save(b, format="WEBP", lossless=True, quality=100)
                else:
                    pil.save(b, format="WEBP", quality=q)
                row.append((q, b.getbuffer().nbytes * 8, b.getvalue()))
            encs.append(row)
            labels.append(int(yi))
            n += 1
        if n >= args.n_images:
            break
    labels_t = torch.tensor(labels[:args.n_images]).to(device)
    encs = encs[:args.n_images]
    print(f"{args.dataset}: {len(encs)} images encoded; "
          f"budget {args.budget} real symbols = {args.budget//2} complex")

    rows = []
    chance = 1.0 / n_cls
    for snr in SNRS:
        if args.channel == "capacity":
            mc = ("capacity", None, float(np.log2(1 + 10 ** (snr / 10))))
        else:
            mc = pick_modcod(snr)
        if mc is None:
            acc = chance
            rows.append((snr, "none (below VL-SNR floor)", "-", 0.0, acc))
            print(f"SNR {snr:+4d} dB | no MODCOD closes         | acc {100*acc:5.1f}% (chance)")
            continue
        name, th, eta = mc
        bit_budget = (args.budget / 2) * eta
        recons, delivered_idx, used_q = [], [], []
        for i, row in enumerate(encs):
            fit = [(q, nb, data) for q, nb, data in row if nb <= bit_budget]
            if not fit:
                continue
            q, nb, data = max(fit, key=lambda r: (r[0] == "lossless", r[1]))
            im = Image.open(io.BytesIO(data)); im.load()
            recons.append(p2t(im))
            delivered_idx.append(i)
            used_q.append(q)
        hits = 0
        if recons:
            with torch.no_grad():
                for s in range(0, len(recons), 64):
                    xr = torch.stack(recons[s:s+64]).to(device)
                    yr = labels_t[torch.tensor(delivered_idx[s:s+64])]
                    hits += (teacher(xr).argmax(1) == yr).sum().item()
        n_img = len(encs)
        n_del = len(recons)
        acc = (hits + (n_img - n_del) * chance) / n_img
        qmode = max(set(used_q), key=used_q.count) if used_q else "-"
        rows.append((snr, name, qmode, n_del / n_img, acc))
        print(f"SNR {snr:+4d} dB | {name:18s} eta={eta:4.2f} | "
              f"bits {bit_budget:8.0f} | delivered {100*n_del/n_img:5.1f}% "
              f"(mode q={qmode}) | acc {100*acc:5.1f}%")

    os.makedirs("results/separation", exist_ok=True)
    tag = "practical" if args.channel == "dvbs2x" else "capacity"
    sfx = "" if args.split == "val" else "_test"
    out = f"results/separation/{args.dataset}_{tag}_b{args.budget}{sfx}.csv"
    with open(out, "w") as f:
        f.write("snr_db,modcod,quality_mode,delivered_frac,accuracy\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.4f},{r[4]:.6f}\n")
    print("saved", out)


if __name__ == "__main__":
    main()
