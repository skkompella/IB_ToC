"""RESISC45 + MSTAR support: registry meta, 45-class head threading, split-file
parsing, grayscale->3ch replication, and the .ipynb_checkpoints purge.
CPU-only; synthetic files in tmp_path, no dataset I/O."""

import os

import torch
from PIL import Image

from data.registry import DATASET_META, dataset_slug, bpp_dim
from data.mstar import _purge_checkpoint_dirs
from data.resisc45 import _RESISC45Split
from models.classifier import ClassifierA, build_classifier_B


def test_registry_meta_new_datasets():
    for name, n_cls in (("resisc45", 45), ("mstar", 10)):
        meta = DATASET_META[name]
        assert meta["img_size"] == 128
        assert meta["latent_hw"] == meta["img_size"] // 16 == 8
        assert meta["num_classes"] == n_cls


def test_dataset_slugs_and_bpp():
    assert dataset_slug("resisc45") == "resisc45_"
    assert dataset_slug("mstar") == "mstar_"
    # latent dims per pixel stays C/256 at 128px
    assert abs(bpp_dim("resisc45", 128) - 0.5) < 1e-9
    assert abs(bpp_dim("mstar", 4) - 4 / 256) < 1e-9


def test_classifier_a_45_classes_on_8x8_latent():
    clf = ClassifierA(latent_channels=32, num_classes=45, arch="conv_se_gap")
    out = clf(torch.randn(2, 32, 8, 8))
    assert out.shape == (2, 45)


def test_classifier_b_45_classes():
    clf = build_classifier_B(num_classes=45, pretrained=False)
    out = clf(torch.randn(2, 3, 128, 128))
    assert out.shape == (2, 45)


def test_resisc45_split_parses_filenames(tmp_path):
    # class name contains underscores -> rsplit('_', 1) must recover it
    for cls, fname in (("tennis_court", "tennis_court_414.jpg"),
                       ("airplane", "airplane_001.jpg")):
        d = tmp_path / cls
        d.mkdir()
        Image.new("RGB", (16, 16)).save(d / fname)
    split = tmp_path / "split.txt"
    split.write_text("tennis_court_414.jpg\nairplane_001.jpg\n")

    ds = _RESISC45Split(str(tmp_path), str(split), transform=lambda im: im)
    assert len(ds) == 2
    # labels index the sorted class-dir list: airplane=0, tennis_court=1
    labels = {os.path.basename(p): y for p, y in ds.samples}
    assert labels == {"tennis_court_414.jpg": 1, "airplane_001.jpg": 0}
    img, y = ds[0]
    assert y == 1


def test_mstar_grayscale_replicated_to_3_channels():
    import torchvision.transforms as T
    tfm = T.Compose([T.CenterCrop(128), T.Grayscale(num_output_channels=3),
                     T.ToTensor()])
    x = tfm(Image.new("L", (158, 158), color=87))
    assert x.shape == (3, 128, 128)
    assert torch.equal(x[0], x[1]) and torch.equal(x[1], x[2])


def test_mstar_purge_removes_checkpoint_dirs(tmp_path):
    good = tmp_path / "train" / "BMP2"
    junk = good / ".ipynb_checkpoints"
    junk.mkdir(parents=True)
    (good / "HB0001.jpeg").write_bytes(b"x")
    (junk / "HB0001-checkpoint.jpeg").write_bytes(b"x")

    _purge_checkpoint_dirs(str(tmp_path))
    assert (good / "HB0001.jpeg").exists()
    assert not junk.exists()
