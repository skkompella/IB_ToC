"""RadioML 1-D IQ pipeline: VAE1d, channel generality, classifier shim,
iq teacher, registry, RF augmentations, loader, end-to-end System A.
CPU-only; synthetic tensors and tmp_path .npy files, no dataset I/O."""

import argparse

import numpy as np
import torch

from data.radioml import RadioMLDataset, get_radioml_loaders
from data.registry import DATASET_META, bpp_dim, dataset_slug
from models.channel import AWGNChannel
from models.classifier import ClassifierA
from models.iq_teacher import build_iq_teacher
from models.pipeline import SystemA
from models.vae1d import VAE1d


def test_vae1d_shapes_and_signed_output():
    model = VAE1d(latent_channels=32).eval()
    x = torch.randn(2, 2, 1024)
    mu, logvar = model.encode(x)
    assert mu.shape == (2, 32, 16) and logvar.shape == (2, 32, 16)
    x_hat = model.decode(mu)
    assert x_hat.shape == (2, 2, 1024)
    # linear output head: reconstructions of signed inputs can go negative
    assert x_hat.min() < 0 or x_hat.max() > 1


def test_channel_norm_generic_dims():
    ch = AWGNChannel()
    z3 = torch.randn(4, 8, 16) * 3.7
    z4 = torch.randn(4, 8, 4, 4) * 3.7
    out3, _ = ch(z3, snr_db=float("inf"))
    out4, _ = ch(z4, snr_db=float("inf"))
    assert torch.allclose((out3 ** 2).mean(dim=[1, 2]), torch.ones(4), atol=1e-4)
    assert torch.allclose((out4 ** 2).mean(dim=[1, 2, 3]), torch.ones(4), atol=1e-4)
    # 4-D result bit-matches the old fixed-dim formula
    ref = z4 / torch.sqrt(torch.mean(z4 ** 2, dim=[1, 2, 3], keepdim=True) + 1e-8)
    assert torch.equal(out4, ref)


def test_classifier_shim_3d_latent():
    for arch in ("conv_se_gap", "gap_linear"):
        clf = ClassifierA(latent_channels=8, num_classes=24, arch=arch)
        out = clf(torch.randn(2, 8, 16))
        assert out.shape == (2, 24), arch
        out4 = clf(torch.randn(2, 8, 4, 4))
        assert out4.shape == (2, 24), arch


def test_iq_teacher():
    model = build_iq_teacher(24)
    out = model(torch.randn(2, 2, 1024))
    assert out.shape == (2, 24)
    assert sum(p.numel() for p in model.parameters()) < 2e6


def test_registry_radioml():
    m = DATASET_META["radioml"]
    assert m["kind"] == "iq" and m["num_classes"] == 24
    assert m["seq_len"] == 1024 and m["latent_len"] == 16 and m["in_channels"] == 2
    assert dataset_slug("radioml") == "radioml_"
    assert abs(bpp_dim("radioml", 32) - 0.25) < 1e-9   # 16*32 / 2048
    assert abs(bpp_dim("radioml", 4) - 4 / 128) < 1e-9


def test_run_name_radioml():
    from train.joint_vib import build_run_name
    args = argparse.Namespace(dataset="radioml", system="A", latent_channels=32,
                              beta=0.01, classifier_arch="conv_se_gap",
                              run_tag="kd1.0T4", no_pretrain=False,
                              clf_no_pretrain=False, lam=1.0)
    name = build_run_name(args)
    assert "radioml_C32" in name and "kd1.0T4" in name, name


def _synthetic_radioml_dir(tmp_path, n_per_split=48):
    rng = np.random.default_rng(0)
    d = tmp_path / "radioml"
    d.mkdir()
    for split in ("train", "val", "test"):
        x = rng.standard_normal((n_per_split, 2, 1024)).astype(np.float32)
        x /= np.sqrt((x ** 2).mean(axis=(1, 2), keepdims=True))
        np.save(d / f"X_{split}.npy", x)
        np.save(d / f"y_{split}.npy",
                np.arange(n_per_split, dtype=np.int64) % 24)
        np.save(d / f"snr_{split}.npy",
                np.full(n_per_split, 10, dtype=np.int16))
    return tmp_path


def test_augmentations_label_preserving(tmp_path):
    root = _synthetic_radioml_dir(tmp_path)
    ds = RadioMLDataset(str(root / "radioml"), "train", augment=True)
    torch.manual_seed(42)
    x_aug, y = ds[0]
    x_raw = torch.from_numpy(np.array(ds.x[0]))
    # rotation + roll preserve power; amp scale perturbs it by at most (1.2)^2
    p_aug = (x_aug ** 2).mean()
    assert 0.8 ** 2 - 1e-4 <= p_aug <= 1.2 ** 2 + 1e-4
    assert not torch.equal(x_aug, x_raw)          # augmentation actually acts
    # determinism under fixed seed
    torch.manual_seed(42)
    x_aug2, _ = ds[0]
    assert torch.equal(x_aug, x_aug2)


def test_loaders_and_clean_val(tmp_path):
    root = _synthetic_radioml_dir(tmp_path)
    train_dl, val_dl, test_dl = get_radioml_loaders(
        data_root=str(root), batch_size=16, num_workers=0, augment=True)
    x, y = next(iter(train_dl))
    assert x.shape == (16, 2, 1024) and x.dtype == torch.float32
    # val never augmented: two fetches identical
    v1 = val_dl.dataset[0][0]
    v2 = val_dl.dataset[0][0]
    assert torch.equal(v1, v2)


def test_kd_active_in_system_b():
    from torch.utils.data import DataLoader, TensorDataset
    from models.pipeline import SystemB
    from train.joint_vib import train_epoch
    torch.manual_seed(42)
    pipe = SystemB(VAE1d(4), AWGNChannel(), build_iq_teacher(5))
    teacher = build_iq_teacher(5).eval()
    x = torch.randn(8, 2, 1024)
    y = torch.randint(0, 5, (8,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    opt = torch.optim.Adam(pipe.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    args = argparse.Namespace(system="B", latent_mask_p=0.0, nc_lambda=0.0,
                              sam_rho=0.0, mixup_alpha=0.0, label_smoothing=0.0,
                              kd_lambda=1.0, kd_T=2.0, kd_snr_gate_db=None, lam=1.0)
    stats = train_epoch(pipe, loader, opt, scaler, args, "cpu",
                        use_amp=False, beta=0.01, teacher=teacher)
    assert stats[6] > 0.0   # kd term actually applied in the B branch


def test_freeze_decoder_excludes_params():
    from models.pipeline import SystemB
    from train.joint_vib import build_optimizer
    pipe = SystemB(VAE1d(8), AWGNChannel(), build_iq_teacher(24))
    args = argparse.Namespace(system="B", freeze_decoder=True, dataset="radioml",
                              lr_head=1e-3, lr_encoder=1e-4, weight_decay=1e-4)
    opt = build_optimizer(pipe, args)
    names = [g["name"] for g in opt.param_groups]
    assert names == ["encoder", "classifier"]
    assert all(not p.requires_grad for p in pipe.vae.decoder.parameters())
    # iq classifier gets the fast-head LR, not the pretrained-ResNet 1e-5
    clf_group = next(g for g in opt.param_groups if g["name"] == "classifier")
    assert clf_group["lr"] == 1e-3


def test_system_b_end_to_end_1d():
    from models.pipeline import SystemB
    from utils.losses import loss_system_B
    torch.manual_seed(42)
    pipe = SystemB(VAE1d(8), AWGNChannel(), build_iq_teacher(24))
    x = torch.randn(2, 2, 1024)
    y = torch.randint(0, 24, (2,))
    y_hat, x_hat, mu, logvar, snr = pipe(x, snr_db=5.0)
    assert y_hat.shape == (2, 24)
    assert x_hat.shape == (2, 2, 1024)
    total, ce, mse, kl = loss_system_B(y_hat, y, x_hat, x, mu, logvar,
                                       beta=0.01, lam=1.0)
    total.backward()


def test_system_a_end_to_end_1d():
    torch.manual_seed(42)
    pipe = SystemA(VAE1d(8), AWGNChannel(),
                   ClassifierA(latent_channels=8, num_classes=24))
    x = torch.randn(2, 2, 1024)
    y_hat, mu, logvar, snr = pipe(x, snr_db=5.0)
    assert y_hat.shape == (2, 24)
    assert mu.shape == (2, 8, 16)
    loss = y_hat.sum() + mu.pow(2).mean()
    loss.backward()   # gradients flow through encoder + channel + head
