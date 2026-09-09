"""VAE contract: spatial latent shapes, [0,1] output, deterministic eval reparam."""

import pytest
import torch

from models.vae import VAE


@pytest.mark.parametrize("C", [4, 128])
def test_encode_decode_shapes(C):
    vae = VAE(latent_channels=C)
    x = torch.rand(2, 3, 64, 64)
    mu, logvar = vae.encode(x)
    assert mu.shape == (2, C, 4, 4)
    assert logvar.shape == (2, C, 4, 4)
    x_hat = vae.decode(mu)
    assert x_hat.shape == (2, 3, 64, 64)
    assert x_hat.min() >= 0.0 and x_hat.max() <= 1.0


def test_reparameterize_deterministic_in_eval():
    vae = VAE(latent_channels=8).eval()
    mu = torch.randn(4, 8, 4, 4)
    logvar = torch.zeros(4, 8, 4, 4)
    assert torch.equal(vae.reparameterize(mu, logvar), mu)


def test_reparameterize_stochastic_in_train():
    vae = VAE(latent_channels=8).train()
    mu = torch.randn(4, 8, 4, 4)
    logvar = torch.zeros(4, 8, 4, 4)
    z1 = vae.reparameterize(mu, logvar)
    z2 = vae.reparameterize(mu, logvar)
    assert not torch.equal(z1, mu)
    assert not torch.equal(z1, z2)
