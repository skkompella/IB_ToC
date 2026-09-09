"""MSTAR 10-class SOC at 128×128 — same DataLoader interface as cifar10.py.

SAR automatic-target-recognition chips: 2,747 train (17° depression) /
2,425 test (15°), 10 vehicle classes, 158×158 grayscale JPEGs. Standard
Operating Conditions protocol: train and test come from different depression
angles, so the test set is the OFFICIAL 15° set and must never be mixed into
train/val. No official val split exists — the 17° set is split 85/15 with a
seeded generator into train/val.

Source: public Hugging Face mirror (Ca111/WST_DRFSL_MSTAR, ~34 MB); its
readme documents the canonical SOC collections
(MSTAR_PUBLIC_{MIXED_TARGETS_CD1,TARGETS_CHIPS_T72_BMP2_BTR70_SLICY}--17_DEG
for train, the CD2/15_DEG counterparts for test). For the paper, cite the
AFRL/DARPA MSTAR public release (SDMS) as the origin.

Grayscale is replicated to 3 channels so the RGB VAE is reused unchanged.
"""
import os
import shutil
import urllib.request
import zipfile

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset, random_split

_DOWNLOAD_URL = ("https://huggingface.co/datasets/Ca111/WST_DRFSL_MSTAR/"
                 "resolve/main/MSTAR.zip")


def download_mstar(data_root="./data"):
    """Download and extract the MSTAR SOC chips if not already present."""
    dest_dir = os.path.join(data_root, "MSTAR")
    if os.path.isdir(dest_dir):
        return dest_dir

    os.makedirs(data_root, exist_ok=True)
    zip_path = os.path.join(data_root, "MSTAR_mirror.zip")
    if not os.path.isfile(zip_path):
        print(f"Downloading MSTAR (~34 MB) from {_DOWNLOAD_URL} ...")
        urllib.request.urlretrieve(_DOWNLOAD_URL, zip_path)
    print("Extracting ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_root)
    _purge_checkpoint_dirs(dest_dir)
    print(f"Extracted to {dest_dir}")
    return dest_dir


def _purge_checkpoint_dirs(dest_dir):
    """Remove stray .ipynb_checkpoints dirs the mirror zip ships (a duplicate
    chip inside train/BMP2) that ImageFolder would otherwise pick up."""
    for root, dirs, _ in os.walk(dest_dir):
        for d in list(dirs):
            if d == ".ipynb_checkpoints":
                shutil.rmtree(os.path.join(root, d))
                dirs.remove(d)


def get_mstar_loaders(data_root="./data", batch_size=64, num_workers=4, seed=42,
                      augment=False, random_erasing=0.0):
    """MSTAR dataloaders at 128×128 (3-channel replicated), [0,1].

    Args:
        augment: when True, apply train-ONLY augmentation (RandomCrop(128)
                 from the 158×158 chip — the standard MSTAR anti-clutter
                 augmentation, cf. AConvNet. NO flips: SAR azimuth/shadow
                 geometry is not flip-invariant). Val/test always use the
                 clean CenterCrop(128) transform.
        random_erasing: probability p for T.RandomErasing (Cutout) appended to
                 the train transform after ToTensor. Only active when
                 augment=True and p>0. Train-ONLY. value=0 keeps pixels in [0,1].

    Returns:
        train_dl, val_dl, test_dl — train/val = seeded 85/15 split of the 17°
        set; test = the official 15° set (untouched).
    """
    dest_dir = download_mstar(data_root)

    eval_transform = T.Compose([
        T.CenterCrop(128),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),  # [0, 1]
    ])
    if augment:
        train_tfms = [
            T.RandomCrop(128),
            T.Grayscale(num_output_channels=3),
            T.ToTensor(),  # [0, 1]
        ]
        if random_erasing > 0:
            train_tfms.append(T.RandomErasing(p=random_erasing, value=0))
        train_transform = T.Compose(train_tfms)
    else:
        train_transform = eval_transform

    # Two views of the 17° folder (augmented / clean), split with the same
    # seeded generator so val indices are identical and never augmented —
    # the eurosat.py pattern.
    train_dir = os.path.join(dest_dir, "train")
    test_dir = os.path.join(dest_dir, "test")
    full_aug = torchvision.datasets.ImageFolder(train_dir, transform=train_transform)
    full_clean = torchvision.datasets.ImageFolder(train_dir, transform=eval_transform)

    n = len(full_aug)
    n_train = int(0.85 * n)
    n_val = n - n_train
    generator = torch.Generator().manual_seed(seed)
    train_split, val_split = random_split(full_aug, [n_train, n_val],
                                          generator=generator)

    train_set = train_split                                   # augmented view
    val_set = Subset(full_clean, val_split.indices)           # clean view
    test_set = torchvision.datasets.ImageFolder(test_dir, transform=eval_transform)

    train_dl = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    test_dl = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=True)

    return train_dl, val_dl, test_dl


if __name__ == "__main__":
    train_dl, val_dl, test_dl = get_mstar_loaders(data_root="./data")
    images, labels = next(iter(train_dl))
    print(f"Train batch shape: {images.shape}")   # expect (64, 3, 128, 128)
    print(f"Split sizes: {len(train_dl.dataset)}/{len(val_dl.dataset)}/{len(test_dl.dataset)}")
    print(f"Pixel range: [{images.min():.3f}, {images.max():.3f}]")
    print("MSTAR loaders OK.")
