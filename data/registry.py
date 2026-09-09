"""Dataset dispatch for the training/eval scripts.

Adding a dataset = one DATASET_META entry + one loader function with the
cifar10 signature (data_root, batch_size, num_workers, seed, augment,
random_erasing) -> (train_dl, val_dl, test_dl).

latent_hw = img_size // 16: the VAE is fully convolutional with four stride-2
stages, so the latent is C x (img_size/16) x (img_size/16).
"""
from data.cifar10 import get_cifar10_loaders
from data.eurosat import get_eurosat_loaders
from data.imagenette import get_imagenette_loaders
from data.mstar import get_mstar_loaders
from data.radioml import get_radioml_loaders
from data.resisc45 import get_resisc45_loaders

# kind: "image" (default when absent) or "iq". Image entries carry
# img_size/latent_hw; iq entries carry seq_len/in_channels/latent_len.
# Consumers branch on meta.get("kind", "image").
DATASET_META = {
    "cifar10":    {"img_size": 64,  "latent_hw": 4, "num_classes": 10},
    "eurosat":    {"img_size": 64,  "latent_hw": 4, "num_classes": 10},
    "imagenette": {"img_size": 128, "latent_hw": 8, "num_classes": 10},
    "mstar":      {"img_size": 128, "latent_hw": 8, "num_classes": 10},
    "resisc45":   {"img_size": 128, "latent_hw": 8, "num_classes": 45},
    "radioml":    {"kind": "iq", "seq_len": 1024, "in_channels": 2,
                   "latent_len": 16, "num_classes": 24},
}

_LOADERS = {
    "cifar10": get_cifar10_loaders,
    "eurosat": get_eurosat_loaders,
    "imagenette": get_imagenette_loaders,
    "mstar": get_mstar_loaders,
    "radioml": get_radioml_loaders,
    "resisc45": get_resisc45_loaders,
}

DATASETS = sorted(DATASET_META)


def get_loaders(dataset, **kwargs):
    """Return (train_dl, val_dl, test_dl) for the named dataset."""
    if dataset not in _LOADERS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choices: {DATASETS}")
    return _LOADERS[dataset](**kwargs)


def dataset_slug(dataset):
    """Filename fragment: empty for cifar10 (backward compatible — all existing
    checkpoint/CSV names stay byte-identical), '{dataset}_' otherwise."""
    return "" if dataset == "cifar10" else f"{dataset}_"


def bpp_dim(dataset, latent_channels):
    """Latent dims per source dimension.

    Images: C * (H/16)*(W/16) / (H*W) = C/256 at any size.
    IQ:     C * latent_len / (in_channels * seq_len)  (radioml: C/128).
    """
    m = DATASET_META[dataset]
    if m.get("kind", "image") == "iq":
        return latent_channels * m["latent_len"] / (m["in_channels"] * m["seq_len"])
    return latent_channels * m["latent_hw"] ** 2 / (m["img_size"] ** 2)
