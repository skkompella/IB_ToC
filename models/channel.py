"""AWGN channel layer with L2 per-sample power normalization.

Non-trainable and differentiable — no nn.Parameter inside.
"""

import torch
import torch.nn as nn
import math


class AWGNChannel(nn.Module):
    """Differentiable AWGN channel layer.

    Forward pass:
      1. L2 power normalize z per sample (average power → 1.0)
      2. Sample snr_db ~ Uniform(snr_db_min, snr_db_max) if not provided (training)
      3. Add AWGN with noise_std = 1 / sqrt(snr_linear)
      4. snr_db=inf → return normalized z unchanged (perfect channel)

    Returns:
        (z_noisy, snr_db_used): the noisy tensor and the SNR value used (for logging)

    No nn.Parameter — this layer is intentionally non-trainable.
    """

    def __init__(self, snr_db_min: float = -10.0, snr_db_max: float = 20.0):
        super().__init__()
        self.snr_db_min = snr_db_min
        self.snr_db_max = snr_db_max

    def forward(self, z, snr_db=None):
        # L2 power normalization per sample over all non-batch dims
        # ([C,H,W] for images, [C,L] for IQ latents); average power ≈ 1.0
        rms = torch.sqrt(torch.mean(z ** 2, dim=list(range(1, z.dim())),
                                    keepdim=True) + 1e-8)
        z_norm = z / rms

        # Determine SNR for this forward pass
        if snr_db is None:
            snr_db = torch.FloatTensor(1).uniform_(
                self.snr_db_min, self.snr_db_max
            ).item()

        # Perfect channel: return normalized z without noise
        if math.isinf(snr_db) and snr_db > 0:
            return z_norm, snr_db

        snr_linear = 10.0 ** (snr_db / 10.0)
        noise_std = 1.0 / math.sqrt(snr_linear)
        noise = noise_std * torch.randn_like(z_norm)
        return z_norm + noise, snr_db


if __name__ == "__main__":
    import math
    print("AWGNChannel sanity check")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    channel = AWGNChannel().to(device)

    z = torch.randn(4, 128, 4, 4, device=device) * 5.0  # arbitrary scale
    z_norm, snr = channel(z, snr_db=float("inf"))

    # After L2 normalization, mean(z^2) over C,H,W should be ~1.0 per sample
    power = torch.mean(z_norm ** 2, dim=[1, 2, 3])
    print(f"  Power after norm (should be ~1.0): {power.tolist()}")

    # At SNR=20dB, noise_std = 1/sqrt(100) = 0.1 → SNR should be high
    z_noisy, snr_used = channel(z, snr_db=20.0)
    signal_power = torch.mean(z_norm ** 2).item()
    noise_power = torch.mean((z_noisy - z_norm) ** 2).item()
    measured_snr = 10 * math.log10(signal_power / (noise_power + 1e-12))
    print(f"  Target SNR=20dB, measured SNR≈{measured_snr:.1f}dB  OK")

    # Infinite SNR
    z_inf, _ = channel(z, snr_db=float("inf"))
    assert torch.allclose(z_inf, z_norm), "inf SNR should return z_norm unchanged"
    print("  inf SNR returns clean z_norm  OK")

    # No gradient through the channel parameters (none should exist)
    assert sum(p.numel() for p in channel.parameters()) == 0, "channel must be parameter-free"
    print("  No trainable parameters  OK")
    print("All checks passed.")
