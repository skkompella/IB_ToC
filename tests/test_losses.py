"""Loss-function invariants (exact KL formula is a CLAUDE.md mandate)."""

import torch
import torch.nn.functional as F

from utils.losses import vae_loss, loss_system_A, loss_system_B


def test_kl_zero_for_standard_normal_posterior():
    mu = torch.zeros(4, 8, 4, 4)
    logvar = torch.zeros(4, 8, 4, 4)
    x = torch.rand(4, 3, 64, 64)
    total, recon, kl = vae_loss(x.clone(), x, mu, logvar, beta=1.0)
    assert abs(kl.item()) < 1e-6
    assert abs(recon.item()) < 1e-6


def test_kl_matches_closed_form():
    # KL(N(mu, sigma^2) || N(0,1)) per element = -0.5*(1 + logvar - mu^2 - exp(logvar))
    mu = torch.full((2, 4, 4, 4), 0.5)
    logvar = torch.full((2, 4, 4, 4), -1.0)
    expected = -0.5 * (1 + (-1.0) - 0.25 - torch.exp(torch.tensor(-1.0)))
    _, _, kl = vae_loss(torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8), mu, logvar)
    assert abs(kl.item() - expected.item()) < 1e-5


def test_free_bits_floors_loss_but_reports_true_kl():
    mu = torch.zeros(4, 8, 4, 4)          # true KL = 0 (collapsed posterior)
    logvar = torch.zeros(4, 8, 4, 4)
    x = torch.rand(4, 3, 64, 64)
    total, recon, kl = vae_loss(x.clone(), x, mu, logvar, beta=1.0, free_bits=0.5)
    assert abs(kl.item()) < 1e-6                    # logged KL stays TRUE (0)
    assert abs(total.item() - 0.5) < 1e-5           # loss floored at free_bits


def test_loss_system_A_composition():
    y_hat = torch.randn(8, 10)
    y = torch.randint(0, 10, (8,))
    mu, logvar = torch.randn(8, 4, 4, 4), torch.randn(8, 4, 4, 4)
    beta = 0.01
    total, ce, kl = loss_system_A(y_hat, y, mu, logvar, beta)
    assert abs(total.item() - (ce + beta * kl)) < 1e-5
    # label smoothing changes CE
    _, ce_ls, _ = loss_system_A(y_hat, y, mu, logvar, beta, label_smoothing=0.1)
    assert ce_ls != ce


def test_loss_system_B_lambda_weighting():
    y_hat = torch.randn(4, 10)
    y = torch.randint(0, 10, (4,))
    x = torch.rand(4, 3, 16, 16)
    x_hat = torch.rand(4, 3, 16, 16)
    mu, logvar = torch.zeros(4, 2, 4, 4), torch.zeros(4, 2, 4, 4)
    t1, ce, mse, kl = loss_system_B(y_hat, y, x_hat, x, mu, logvar, beta=0.0, lam=1.0)
    t0, _, _, _ = loss_system_B(y_hat, y, x_hat, x, mu, logvar, beta=0.0, lam=0.0)
    assert abs((t1 - t0).item() - mse) < 1e-5  # lam scales the MSE term only
