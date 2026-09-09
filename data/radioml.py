"""RadioML 2018.01A reduced subset — IQ frames, same DataLoader interface
as cifar10.py.

72,000 frames of [2, 1024] float32 (unit-power normalized at extraction),
24 modulation classes, capture SNR >= +10 dB; per-class split 2100/450/450
(50,400 / 10,800 / 10,800). Produced by data/prepare_radioml.py from the
DeepSig GOLD_XYZ_OSC.0001_1024.hdf5 — see that script's docstring.

Train-only RF augmentations (standard label-preserving AMC set, cf. the
rotation augmentation of the O'Shea 2018 lineage):
  1. random phase rotation theta ~ U(0, 2pi): 2x2 rotation of (I, Q) —
     carrier phase is random per frame, so exactly label-preserving;
  2. random circular time shift (torch.roll) — frames are windows of a
     continuous stream;
  3. random amplitude scale ~ U(0.8, 1.2) — mild gain robustness.
Conjugate/spectral flip is deliberately omitted: it mirrors the spectrum and
AM-SSB-WC/SC sideband labels are not flip-safe. `random_erasing` is accepted
for interface compatibility and IGNORED (a time-masking Cutout1d is a
possible future addition).
"""
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class RadioMLDataset(Dataset):
    """.npy-backed IQ frames. augment=True enables the train-time RF set."""

    def __init__(self, data_dir, split, augment=False):
        x_path = os.path.join(data_dir, f"X_{split}.npy")
        if not os.path.isfile(x_path):
            raise FileNotFoundError(
                f"{x_path} not found — run `python3 data/prepare_radioml.py` "
                "(see its docstring for the download step) first.")
        self.x = np.load(x_path, mmap_mode="r")
        self.y = np.load(os.path.join(data_dir, f"y_{split}.npy"))
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.from_numpy(np.array(self.x[idx]))   # [2, 1024] float32
        if self.augment:
            theta = torch.rand(()) * (2 * torch.pi)
            c, s = torch.cos(theta), torch.sin(theta)
            rot = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
            x = rot @ x
            x = torch.roll(x, shifts=int(torch.randint(0, x.shape[1], ())), dims=1)
            x = x * (0.8 + 0.4 * torch.rand(()))
        return x, int(self.y[idx])


def get_radioml_loaders(data_root="./data", batch_size=64, num_workers=4, seed=42,
                        augment=False, random_erasing=0.0):
    """RadioML dataloaders. Same interface as cifar10.

    Args:
        augment: when True, apply the train-ONLY RF augmentation set (phase
                 rotation + circular shift + amplitude scale). Val/test are
                 always clean.
        random_erasing: accepted for interface compatibility, IGNORED.

    Returns:
        train_dl, val_dl, test_dl   (50,400 / 10,800 / 10,800)
    """
    data_dir = os.path.join(data_root, "radioml")
    train_set = RadioMLDataset(data_dir, "train", augment=augment)
    val_set = RadioMLDataset(data_dir, "val", augment=False)
    test_set = RadioMLDataset(data_dir, "test", augment=False)

    train_dl = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    test_dl = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=True)
    return train_dl, val_dl, test_dl


def class_names(data_root="./data"):
    with open(os.path.join(data_root, "radioml", "meta.json")) as f:
        return json.load(f)["class_names"]


if __name__ == "__main__":
    train_dl, val_dl, test_dl = get_radioml_loaders(data_root="./data", augment=True)
    x, y = next(iter(train_dl))
    print(f"Train batch shape: {x.shape}")   # expect (64, 2, 1024)
    print(f"Split sizes: {len(train_dl.dataset)}/{len(val_dl.dataset)}/{len(test_dl.dataset)}")
    print(f"Per-frame power (should be ~1 modulo amp-scale aug): "
          f"{(x ** 2).mean(dim=[1, 2]).mean():.3f}")
    print(f"Label range: [{y.min()}, {y.max()}] (24 classes)")
    print("RadioML loaders OK.")
