"""ImageNette 128x128 support: fully-conv VAE at 8x8 latent, registry meta,
bpp math, and dataset-slugged naming (with cifar10 names byte-identical to the
legacy scheme). CPU-only; no dataset I/O."""

import argparse

import torch

from data.registry import DATASET_META, dataset_slug, bpp_dim
from models.vae import VAE
from models.classifier import ClassifierA
from train.joint_vib import build_run_name


def test_vae_is_fully_convolutional_at_128():
    vae = VAE(latent_channels=8)
    x = torch.rand(2, 3, 128, 128)
    mu, logvar = vae.encode(x)
    assert mu.shape == (2, 8, 8, 8)
    assert logvar.shape == (2, 8, 8, 8)
    x_hat = vae.decode(mu)
    assert x_hat.shape == (2, 3, 128, 128)


def test_conv_se_gap_head_accepts_8x8_latent():
    head = ClassifierA(latent_channels=8, arch="conv_se_gap")
    assert head(torch.rand(2, 8, 8, 8)).shape == (2, 10)


def test_registry_meta_matches_vae_downsampling():
    for name, m in DATASET_META.items():
        if m.get("kind", "image") != "image":
            continue  # iq datasets carry seq_len/latent_len instead
        assert m["img_size"] // 16 == m["latent_hw"], name
        assert m["num_classes"] >= 2, name  # 10 for all but resisc45 (45)
    assert DATASET_META["cifar10"]["latent_hw"] == 4
    assert DATASET_META["imagenette"]["latent_hw"] == 8


def test_bpp_dim_is_c_over_256_at_both_scales():
    # C * (H/16)^2 / H^2 = C/256 independent of resolution.
    assert bpp_dim("cifar10", 128) == 0.5
    assert bpp_dim("imagenette", 128) == 0.5
    assert bpp_dim("imagenette", 4) == 4 / 256
    assert bpp_dim("eurosat", 128) == 0.5


def _args(**kw):
    defaults = dict(system="A", latent_channels=128, classifier_arch="conv_se_gap",
                    beta=0.01, lam=1.0, no_pretrain=False, no_head_warmup=True,
                    run_tag="kd1.0T2")
    defaults.update(kw)
    return argparse.Namespace(**defaults)


def test_run_name_gains_slug_for_imagenette():
    a = _args(dataset="imagenette")
    assert build_run_name(a) == \
        "joint_nohead_A_imagenette_C128_beta0.01_conv_se_gap_kd1.0T2"


def test_run_name_gains_slug_for_eurosat():
    a = _args(dataset="eurosat")
    assert build_run_name(a) == \
        "joint_nohead_A_eurosat_C128_beta0.01_conv_se_gap_kd1.0T2"


def test_run_name_unchanged_for_cifar10_and_legacy_args():
    # Explicit cifar10 and dataset-less args (old callers/tests) must both
    # produce the exact legacy name.
    legacy = "joint_nohead_A_C128_beta0.01_conv_se_gap_kd1.0T2"
    assert build_run_name(_args(dataset="cifar10")) == legacy
    assert build_run_name(_args()) == legacy


def test_dataset_slug_backward_compatible():
    assert dataset_slug("cifar10") == ""
    assert dataset_slug("imagenette") == "imagenette_"
    assert dataset_slug("eurosat") == "eurosat_"
