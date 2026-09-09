"""SystemA / SystemB end-to-end forward contracts (CPU, tiny batch)."""

import torch

from models.vae import VAE
from models.channel import AWGNChannel
from models.classifier import ClassifierA, build_classifier_B
from models.pipeline import SystemA, SystemB


def test_system_a_forward():
    C = 8
    pipe = SystemA(VAE(latent_channels=C), AWGNChannel(), ClassifierA(latent_channels=C))
    pipe.train()
    x = torch.rand(2, 3, 64, 64)
    y_hat, mu, logvar, snr = pipe(x)
    assert y_hat.shape == (2, 10)
    assert mu.shape == (2, C, 4, 4)
    assert -10.0 <= snr <= 20.0  # default training range


def test_system_a_eval_fixed_snr():
    C = 4
    pipe = SystemA(VAE(latent_channels=C), AWGNChannel(), ClassifierA(latent_channels=C))
    pipe.eval()
    with torch.no_grad():
        _, _, _, snr = pipe(torch.rand(2, 3, 64, 64), snr_db=float("inf"))
    assert snr == float("inf")


def test_system_b_forward():
    C = 8
    pipe = SystemB(VAE(latent_channels=C), AWGNChannel(),
                   build_classifier_B(pretrained=False))
    pipe.train()
    x = torch.rand(2, 3, 64, 64)
    y_hat, x_hat, mu, logvar, snr = pipe(x)
    assert y_hat.shape == (2, 10)
    assert x_hat.shape == (2, 3, 64, 64)
    assert x_hat.min() >= 0.0 and x_hat.max() <= 1.0
