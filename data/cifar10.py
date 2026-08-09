import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset, random_split


def get_cifar10_loaders(data_root="./data", batch_size=128, num_workers=4, seed=42,
                        augment=False, random_erasing=0.0):
    """CIFAR-10 dataloaders with 64×64 bilinear upsample and [0,1] normalization.

    Args:
        augment: when True, apply train-ONLY data augmentation (RandomCrop with
                 padding + RandomHorizontalFlip on the native 32×32 image, before
                 the 64× upsample). Val/test always use the clean transform, so the
                 evaluation set is never corrupted. Default False preserves the
                 original behavior (clean transform everywhere) for VAE pretraining
                 and all prior experiments.
        random_erasing: probability p for T.RandomErasing (Cutout) appended to the
                 train transform after ToTensor. Only active when augment=True and
                 p>0. Train-ONLY; val/test never erased. Default 0.0 = off.

    Returns:
        train_dl, val_dl, test_dl
        Split: 40k train / 10k val / 10k test
    """
    eval_transform = T.Compose([
        T.Resize(64, interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),  # [0, 1]
    ])
    if augment:
        train_tfms = [
            T.RandomCrop(32, padding=4),          # native CIFAR resolution
            T.RandomHorizontalFlip(),
            T.Resize(64, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),  # [0, 1]
        ]
        # Optional Cutout/Random Erasing — must follow ToTensor (operates on a
        # tensor). Train-ONLY: never added to eval_transform, so val/test stay
        # clean. Default random_erasing=0.0 leaves this off.
        if random_erasing > 0:
            # value=0 (zero-fill Cutout) keeps pixels in [0,1] — consistent with
            # the pipeline's normalization and the clean val/test domain. "random"
            # fill would push train pixels to ~[-3,3.5], an eval-time mismatch.
            train_tfms.append(T.RandomErasing(p=random_erasing, value=0))
        train_transform = T.Compose(train_tfms)
    else:
        train_transform = eval_transform

    # Two views of the train split: augmented (for the train subset) and clean
    # (for the val subset). The split indices are identical because random_split
    # is driven by the same seeded generator, so val never sees augmentation.
    full_train_aug = torchvision.datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=train_transform
    )
    full_train_clean = torchvision.datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=eval_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=eval_transform
    )

    n_train = int(0.8 * len(full_train_aug))  # 40k
    n_val = len(full_train_aug) - n_train     # 10k
    generator = torch.Generator().manual_seed(seed)
    train_split, val_split = random_split(full_train_aug, [n_train, n_val], generator=generator)
    train_set = train_split                              # augmented view
    val_set = Subset(full_train_clean, val_split.indices)  # clean view, same indices

    train_dl = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    test_dl = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=True)

    return train_dl, val_dl, test_dl


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from utils.visualization import show_grid

    train_dl, val_dl, test_dl = get_cifar10_loaders(data_root="./data")
    images, labels = next(iter(train_dl))
    print(f"Train batch shape: {images.shape}")   # expect (128, 3, 64, 64)
    print(f"Val batches: {len(val_dl)}, Test batches: {len(test_dl)}")
    print(f"Pixel range: [{images.min():.3f}, {images.max():.3f}]")
    show_grid(images[:25], nrow=5, title="CIFAR-10 samples (64×64)", save_path="results/cifar10_sample_grid.png")
    print("Grid saved to results/cifar10_sample_grid.png")
