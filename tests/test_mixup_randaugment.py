"""Mixup + RandAugment knobs for joint_vib. CPU-only, tiny tensors; the loader
test reads only the split txt files, no images."""

import argparse

import torch
from torch.utils.data import DataLoader, TensorDataset

from data.resisc45 import get_resisc45_loaders
from models.channel import AWGNChannel
from models.classifier import ClassifierA
from models.pipeline import SystemA
from models.vae import VAE
from train.joint_vib import train_epoch


def test_resisc45_loader_randaugment_kwarg():
    import torchvision.transforms as T
    train_dl, _, _ = get_resisc45_loaders(
        data_root="./data", num_workers=0, augment=True, randaugment=True)
    kinds = [type(t) for t in train_dl.dataset.transform.transforms]
    assert T.RandAugment in kinds
    # off by default
    train_dl, _, _ = get_resisc45_loaders(
        data_root="./data", num_workers=0, augment=True)
    kinds = [type(t) for t in train_dl.dataset.transform.transforms]
    assert T.RandAugment not in kinds


def _tiny_args(**kw):
    base = dict(system="A", latent_mask_p=0.0, nc_lambda=0.0, sam_rho=0.0,
                mixup_alpha=0.0, label_smoothing=0.0, kd_lambda=0.0,
                kd_T=4.0, kd_snr_gate_db=None, lam=1.0)
    base.update(kw)
    return argparse.Namespace(**base)


def test_train_epoch_mixup_path_runs():
    torch.manual_seed(42)
    vae = VAE(latent_channels=4)
    pipeline = SystemA(vae, AWGNChannel(), ClassifierA(4, num_classes=5))
    x = torch.rand(8, 3, 64, 64)
    y = torch.randint(0, 5, (8,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    opt = torch.optim.Adam(pipeline.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    args = _tiny_args(mixup_alpha=0.4)
    stats = train_epoch(pipeline, loader, opt, scaler, args, "cpu",
                        use_amp=False, beta=0.01)
    for v in stats:
        assert torch.isfinite(torch.tensor(float(v))), stats
