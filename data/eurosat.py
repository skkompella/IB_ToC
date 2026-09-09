"""EuroSAT RGB at native 64×64 — same DataLoader interface as cifar10.py.

27,000 Sentinel-2 satellite images, 10 land-use/land-cover classes, downloaded
by torchvision from its Hugging Face mirror (~90 MB, MD5-verified). No official
split, so we use a seeded 70/15/15 random split (18,900/4,050/4,050) matching
the from-scratch benchmark split of arXiv:2510.15527.
"""
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset, random_split


def get_eurosat_loaders(data_root="./data", batch_size=128, num_workers=4, seed=42,
                        augment=False, random_erasing=0.0):
    """EuroSAT dataloaders at native 64×64, [0,1]. Same interface as cifar10.

    Args:
        augment: when True, apply train-ONLY augmentation (RandomCrop(64, pad 4)
                 + horizontal AND vertical flips — satellite imagery is
                 flip-invariant). Val/test always use the clean transform.
        random_erasing: probability p for T.RandomErasing (Cutout) appended to
                 the train transform after ToTensor. Only active when
                 augment=True and p>0. Train-ONLY. value=0 keeps pixels in [0,1].

    Returns:
        train_dl, val_dl, test_dl   (70/15/15 seeded split)
    """
    eval_transform = T.Compose([
        T.ToTensor(),  # native 64x64, [0, 1]
    ])
    if augment:
        train_tfms = [
            T.RandomCrop(64, padding=4),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ToTensor(),  # [0, 1]
        ]
        if random_erasing > 0:
            train_tfms.append(T.RandomErasing(p=random_erasing, value=0))
        train_transform = T.Compose(train_tfms)
    else:
        train_transform = eval_transform

    # Two views of the same folder (augmented / clean), split with the same
    # seeded generator so val/test indices are identical and never augmented —
    # the cifar10.py pattern.
    full_aug = torchvision.datasets.EuroSAT(
        root=data_root, transform=train_transform, download=True)
    full_clean = torchvision.datasets.EuroSAT(
        root=data_root, transform=eval_transform, download=False)

    n = len(full_aug)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    n_test = n - n_train - n_val
    generator = torch.Generator().manual_seed(seed)
    train_split, val_split, test_split = random_split(
        full_aug, [n_train, n_val, n_test], generator=generator)

    train_set = train_split                                   # augmented view
    val_set = Subset(full_clean, val_split.indices)           # clean view
    test_set = Subset(full_clean, test_split.indices)         # clean view

    train_dl = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    test_dl = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=True)

    return train_dl, val_dl, test_dl


if __name__ == "__main__":
    train_dl, val_dl, test_dl = get_eurosat_loaders(data_root="./data")
    images, labels = next(iter(train_dl))
    print(f"Train batch shape: {images.shape}")   # expect (128, 3, 64, 64)
    print(f"Split sizes: {len(train_dl.dataset)}/{len(val_dl.dataset)}/{len(test_dl.dataset)}")
    print(f"Pixel range: [{images.min():.3f}, {images.max():.3f}]")
    print("EuroSAT loaders OK.")
