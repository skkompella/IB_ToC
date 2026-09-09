"""ImageNette at 128×128 — same DataLoader interface as cifar10.py.

Downloads the 160px split from fast.ai. 10 classes (a subset of ImageNet),
~9.5k train images; the val folder is split 50/50 (seeded) into val/test.
"""
import os
import tarfile
import urllib.request

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, random_split


_DOWNLOAD_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"


def download_imagenette(data_root="./data"):
    """Download and extract imagenette2-160 if not already present."""
    dest_dir = os.path.join(data_root, "imagenette2-160")
    if os.path.isdir(dest_dir):
        print(f"ImageNette already at {dest_dir}")
        return dest_dir

    os.makedirs(data_root, exist_ok=True)
    tgz_path = os.path.join(data_root, "imagenette2-160.tgz")
    if not os.path.isfile(tgz_path):
        print(f"Downloading ImageNette from {_DOWNLOAD_URL} ...")
        urllib.request.urlretrieve(_DOWNLOAD_URL, tgz_path)
    print("Extracting ...")
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(data_root)
    print(f"Extracted to {dest_dir}")
    return dest_dir


def get_imagenette_loaders(data_root="./data", batch_size=64, num_workers=4, seed=42,
                           augment=False, random_erasing=0.0):
    """ImageNette dataloaders at 128×128, [0,1]. Same interface as cifar10.

    Args:
        augment: when True, apply train-ONLY augmentation (Resize(160) +
                 RandomCrop(128) + RandomHorizontalFlip — mirrors the CIFAR
                 crop-then-resize pattern for the 160px source images).
                 Val/test always use the clean CenterCrop transform.
        random_erasing: probability p for T.RandomErasing (Cutout) appended to
                 the train transform after ToTensor. Only active when
                 augment=True and p>0. Train-ONLY. value=0 keeps pixels in [0,1].

    Returns:
        train_dl, val_dl, test_dl
    """
    dest_dir = download_imagenette(data_root)

    eval_transform = T.Compose([
        T.Resize(128, interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(128),
        T.ToTensor(),  # [0, 1]
    ])
    if augment:
        train_tfms = [
            T.Resize(160, interpolation=T.InterpolationMode.BILINEAR),
            T.RandomCrop(128),
            T.RandomHorizontalFlip(),
            T.ToTensor(),  # [0, 1]
        ]
        if random_erasing > 0:
            train_tfms.append(T.RandomErasing(p=random_erasing, value=0))
        train_transform = T.Compose(train_tfms)
    else:
        train_transform = eval_transform

    train_dir = os.path.join(dest_dir, "train")
    val_dir = os.path.join(dest_dir, "val")

    train_set = torchvision.datasets.ImageFolder(train_dir, transform=train_transform)
    val_full = torchvision.datasets.ImageFolder(val_dir, transform=eval_transform)

    n_val = len(val_full) // 2
    n_test = len(val_full) - n_val
    generator = torch.Generator().manual_seed(seed)
    val_set, test_set = random_split(val_full, [n_val, n_test], generator=generator)

    train_dl = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    test_dl = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=True)

    return train_dl, val_dl, test_dl


if __name__ == "__main__":
    train_dl, val_dl, test_dl = get_imagenette_loaders(data_root="./data")
    images, labels = next(iter(train_dl))
    print(f"Train batch shape: {images.shape}")   # expect (64, 3, 128, 128)
    print(f"Val batches: {len(val_dl)}, Test batches: {len(test_dl)}")
    print(f"Pixel range: [{images.min():.3f}, {images.max():.3f}]")
    print("ImageNette scaffold OK.")
