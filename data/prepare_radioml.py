"""One-shot RadioML 2018.01A subset extraction.

Reads the 21.45 GB GOLD_XYZ_OSC.0001_1024.hdf5 (X [2555904,1024,2] float32,
Y one-hot [2555904,24], Z SNR [2555904,1]; laid out as 24 class blocks x
26 SNR bins (-20..+30 dB, 2 dB steps) x 4096 frames) and writes the reduced
training subset used by data/radioml.py:

  - capture SNR >= +10 dB (11 bins), 3,000 frames/class stratified-uniform
    across bins, seeded rng(42), 24 classes -> 72,000 frames
  - per-class split 2100/450/450 -> 50,400 / 10,800 / 10,800
  - frames transposed to [N, 2, 1024] float32 and unit-power normalized
    (x / sqrt(mean(x^2))) -- the loaders never rescale
  - outputs: data/radioml/{X,y,snr}_{train,val,test}.npy + meta.json

Every (class, bin) block's Y and Z are VERIFIED against the expected layout
before use; a mismatch aborts. h5py slices one 4096-frame block at a time
(~33 MB) -- the full file is never loaded.

Usage:
    python3 data/prepare_radioml.py [--h5_dir data/radioml] [--delete-source]

--delete-source removes the HDF5 (and any downloaded .zip) ONLY after the
final self-check passes.
"""
import argparse
import glob
import json
import os

import numpy as np

N_CLASSES = 24
N_BINS = 26
BLOCK = 4096
SNR_MIN_DB = 10
FRAMES_PER_CLASS = 3000
SPLIT = (2100, 450, 450)  # train/val/test per class
SEED = 42


def find_hdf5(h5_dir):
    hits = sorted(glob.glob(os.path.join(h5_dir, "*.hdf5")) +
                  glob.glob(os.path.join(h5_dir, "*.h5")))
    if len(hits) != 1:
        raise FileNotFoundError(
            f"Expected exactly one .hdf5 in {h5_dir}, found {hits}. "
            "Download GOLD_XYZ_OSC.0001_1024.hdf5 there first.")
    return hits[0]


def load_class_names(h5_dir):
    path = os.path.join(h5_dir, "classes-fixed.json")
    if os.path.isfile(path):
        with open(path) as f:
            names = json.load(f)
        if len(names) == N_CLASSES:
            return names
    return [f"class_{i}" for i in range(N_CLASSES)]


def extract_subset(h5_path, out_dir, seed=SEED):
    import h5py

    snr_bins = list(range(-20, 31, 2))
    keep_bins = [b for b in snr_bins if b >= SNR_MIN_DB]  # 11 bins
    rng = np.random.default_rng(seed)

    # per-bin allocation of FRAMES_PER_CLASS, as even as possible
    base, rem = divmod(FRAMES_PER_CLASS, len(keep_bins))
    per_bin = [base + (1 if i < rem else 0) for i in range(len(keep_bins))]

    xs = {s: [] for s in ("train", "val", "test")}
    ys = {s: [] for s in ("train", "val", "test")}
    snrs = {s: [] for s in ("train", "val", "test")}

    with h5py.File(h5_path, "r") as f:
        X, Y, Z = f["X"], f["Y"], f["Z"]
        assert X.shape == (N_CLASSES * N_BINS * BLOCK, 1024, 2), X.shape
        for cls in range(N_CLASSES):
            cls_x, cls_snr = [], []
            for bi, snr_db in enumerate(keep_bins):
                bin_idx = snr_bins.index(snr_db)
                start = (cls * N_BINS + bin_idx) * BLOCK
                y_blk = Y[start:start + BLOCK]
                z_blk = Z[start:start + BLOCK]
                # verify the assumed block layout — abort loudly on mismatch
                assert (y_blk.argmax(axis=1) == cls).all(), \
                    f"Y mismatch at class {cls}, snr {snr_db}"
                assert (z_blk[:, 0] == snr_db).all(), \
                    f"Z mismatch at class {cls}, snr {snr_db}"
                pick = np.sort(rng.choice(BLOCK, size=per_bin[bi], replace=False))
                x_blk = X[start:start + BLOCK][pick]      # [n, 1024, 2]
                cls_x.append(x_blk)
                cls_snr.append(np.full(per_bin[bi], snr_db, dtype=np.int16))

            cls_x = np.concatenate(cls_x)                  # [3000, 1024, 2]
            cls_snr = np.concatenate(cls_snr)
            order = rng.permutation(FRAMES_PER_CLASS)
            cls_x, cls_snr = cls_x[order], cls_snr[order]

            # [N, 2, 1024] float32, unit average power per frame
            cls_x = np.ascontiguousarray(cls_x.transpose(0, 2, 1), dtype=np.float32)
            rms = np.sqrt((cls_x ** 2).mean(axis=(1, 2), keepdims=True) + 1e-12)
            cls_x = cls_x / rms

            n_tr, n_va, _ = SPLIT
            bounds = {"train": (0, n_tr), "val": (n_tr, n_tr + n_va),
                      "test": (n_tr + n_va, FRAMES_PER_CLASS)}
            for s, (a, b) in bounds.items():
                xs[s].append(cls_x[a:b])
                ys[s].append(np.full(b - a, cls, dtype=np.int64))
                snrs[s].append(cls_snr[a:b])
            print(f"  class {cls:2d}: {FRAMES_PER_CLASS} frames extracted")

    os.makedirs(out_dir, exist_ok=True)
    for s in ("train", "val", "test"):
        np.save(os.path.join(out_dir, f"X_{s}.npy"), np.concatenate(xs[s]))
        np.save(os.path.join(out_dir, f"y_{s}.npy"), np.concatenate(ys[s]))
        np.save(os.path.join(out_dir, f"snr_{s}.npy"), np.concatenate(snrs[s]))

    meta = {
        "source": os.path.basename(h5_path),
        "seed": seed,
        "snr_bins_kept": keep_bins,
        "frames_per_class": FRAMES_PER_CLASS,
        "split_per_class": SPLIT,
        "normalization": "per-frame unit average power (x / sqrt(mean(x^2)))",
        "class_names": load_class_names(os.path.dirname(h5_path)),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def verify_subset(out_dir):
    sizes = {"train": SPLIT[0] * N_CLASSES, "val": SPLIT[1] * N_CLASSES,
             "test": SPLIT[2] * N_CLASSES}
    for s, n in sizes.items():
        X = np.load(os.path.join(out_dir, f"X_{s}.npy"), mmap_mode="r")
        y = np.load(os.path.join(out_dir, f"y_{s}.npy"))
        snr = np.load(os.path.join(out_dir, f"snr_{s}.npy"))
        assert X.shape == (n, 2, 1024), (s, X.shape)
        assert y.shape == (n,) and snr.shape == (n,), (s, y.shape, snr.shape)
        counts = np.bincount(y, minlength=N_CLASSES)
        assert (counts == n // N_CLASSES).all(), (s, counts)
        assert snr.min() >= SNR_MIN_DB, (s, snr.min())
        sample = np.asarray(X[:256], dtype=np.float64)
        power = (sample ** 2).mean(axis=(1, 2))
        assert np.abs(power - 1.0).max() < 1e-3, power.max()
    print("Subset verification PASSED.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5_dir", default="data/radioml")
    p.add_argument("--out_dir", default="data/radioml")
    p.add_argument("--delete-source", action="store_true",
                   help="Delete the HDF5 and any .zip after verification passes.")
    args = p.parse_args()

    h5_path = find_hdf5(args.h5_dir)
    print(f"Extracting from {h5_path} ...")
    extract_subset(h5_path, args.out_dir)
    verify_subset(args.out_dir)

    if args.delete_source:
        os.remove(h5_path)
        for z in glob.glob(os.path.join(args.h5_dir, "*.zip")):
            os.remove(z)
        print(f"Deleted source: {h5_path} (+ zips). Safe to proceed.")
    else:
        print(f"Kept source file. Delete manually or re-run with --delete-source.")


if __name__ == "__main__":
    main()
