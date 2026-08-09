"""Loss functions for IB-ToC training stages."""

import torch
import torch.nn.functional as F


def vae_loss(x_hat, x, mu, logvar, beta=1.0, free_bits=0.0):
    """Stage 1 & 2 pretraining loss: MSE reconstruction + beta * KL divergence.

    KL formula: -0.5 * mean(1 + logvar - mu^2 - exp(logvar))
    Uses mean reduction over all elements (batch × C × H × W).

    free_bits (nats per latent dimension): when > 0, the KL term used in the LOSS
    is floored per latent dimension at this value (clamp(kl_per_dim, min=free_bits)).
    This prevents posterior collapse — the latent is forced to carry at least
    `free_bits` nats/dim regardless of beta. The RETURNED kl is always the TRUE
    (unclamped) mean KL so collapse remains observable in logs. free_bits=0.0 is a
    no-op (returns to the plain mean-KL objective).

    Returns:
        total_loss, recon_loss, kl_loss (true/unclamped, for logging)
    """
    recon = F.mse_loss(x_hat, x, reduction="mean")
    kl_per_elem = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())  # [B, C, H, W]
    kl = kl_per_elem.mean()  # TRUE KL — returned for logging
    if free_bits > 0.0:
        kl_per_dim = kl_per_elem.mean(dim=0)  # [C, H, W] mean over batch
        kl_loss = torch.clamp(kl_per_dim, min=free_bits).mean()
    else:
        kl_loss = kl
    total = recon + beta * kl_loss
    return total, recon, kl


def vib_loss(x_hat, x, mu, logvar, y_hat, y, beta):
    """Stage 3 VIB loss: CE + beta * KL.

    For System B (reconstructed classifier), x_hat and x are used.
    For System A (compressed classifier), pass x_hat=None, x=None to skip recon.

    Returns:
        total_loss, recon_loss, kl_loss, ce_loss
    """
    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    ce = F.cross_entropy(y_hat, y)
    total = ce + beta * kl

    if x_hat is not None and x is not None:
        recon = F.mse_loss(x_hat, x, reduction="mean")
    else:
        recon = torch.tensor(0.0, device=ce.device)

    return total, recon, kl, ce


def loss_system_A(y_hat, y, mu, logvar, beta, label_smoothing=0.0):
    """System A VIB loss: CE + beta * KL.

    KL is from clean encoder outputs (mu, logvar) — NOT from z_noisy.
    beta=0.0 reduces to pure cross-entropy (no IB regularization).
    label_smoothing (default 0.0 = off) smooths the CE targets to curb
    classifier overfitting on the compressed latent.

    Returns:
        total_loss (Tensor), ce (float), kl (float)
    """
    ce  = F.cross_entropy(y_hat, y, label_smoothing=label_smoothing)
    kl  = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    return ce + beta * kl, ce.item(), kl.item()


def loss_system_B(y_hat, y, x_hat, x, mu, logvar, beta, lam=1.0):
    """System B VIB loss: CE + lam * MSE + beta * KL.

    lam=1.0 (default): reconstruction and classification equally weighted.
    lam=0.0 (ablation): decoder receives no direct gradient; system degenerates
                        toward System A behavior. CE still flows through z_noisy
                        back to the encoder, so noise robustness is still learned.

    KL is from clean encoder outputs (mu, logvar) — NOT from z_noisy.

    Returns:
        total_loss (Tensor), ce (float), mse (float), kl (float)
    """
    ce  = F.cross_entropy(y_hat, y)
    mse = F.mse_loss(x_hat, x, reduction="mean")
    kl  = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    return ce + lam * mse + beta * kl, ce.item(), mse.item(), kl.item()


if __name__ == "__main__":
    print("Loss function sanity checks")

    B, C, H, W = 4, 32, 4, 4

    # KL should be 0 when mu=0, logvar=0 (q = p = N(0,1))
    mu = torch.zeros(B, C, H, W)
    logvar = torch.zeros(B, C, H, W)
    x = torch.rand(B, 3, 64, 64)
    x_hat = x.clone()
    total, recon, kl = vae_loss(x_hat, x, mu, logvar, beta=1.0)
    assert abs(kl.item()) < 1e-5, f"KL not 0 for N(0,1): {kl.item()}"
    assert abs(recon.item()) < 1e-5, f"MSE not 0 for identical inputs: {recon.item()}"
    print(f"  vae_loss(mu=0, logvar=0, x_hat=x): total={total.item():.6f}  OK")

    # KL should be positive when mu != 0
    mu2 = torch.ones(B, C, H, W)
    _, _, kl2 = vae_loss(x_hat, x, mu2, logvar, beta=1.0)
    assert kl2.item() > 0, "KL should be positive for non-zero mu"
    print(f"  vae_loss(mu=1, logvar=0): KL={kl2.item():.4f} > 0  OK")

    # VIB loss
    y_hat = torch.randn(B, 10)
    y = torch.randint(0, 10, (B,))
    total_vib, recon_vib, kl_vib, ce_vib = vib_loss(None, None, mu, logvar, y_hat, y, beta=0.1)
    assert recon_vib.item() == 0.0, "recon should be 0 when x_hat=None"
    print(f"  vib_loss (System A): CE={ce_vib.item():.4f}, KL={kl_vib.item():.6f}  OK")
    print("All checks passed.")
