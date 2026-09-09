"""AWGNChannel invariants (CLAUDE.md mandates: L2 power norm, non-trainable)."""

import math

import torch

from models.channel import AWGNChannel


def test_unit_power_after_normalization():
    ch = AWGNChannel()
    z = torch.randn(4, 128, 4, 4) * 7.3  # arbitrary scale
    z_norm, _ = ch(z, snr_db=float("inf"))
    power = torch.mean(z_norm ** 2, dim=[1, 2, 3])
    assert torch.allclose(power, torch.ones(4), atol=1e-3)


def test_measured_snr_matches_target():
    ch = AWGNChannel()
    z = torch.randn(64, 32, 4, 4)
    z_norm, _ = ch(z, snr_db=float("inf"))
    z_noisy, snr_used = ch(z, snr_db=20.0)
    assert snr_used == 20.0
    noise_power = torch.mean((z_noisy - z_norm) ** 2).item()
    measured = 10 * math.log10(1.0 / noise_power)
    assert abs(measured - 20.0) < 1.0  # within 1 dB on a large batch


def test_inf_snr_is_noiseless_passthrough():
    ch = AWGNChannel()
    z = torch.randn(2, 8, 4, 4)
    out1, snr = ch(z, snr_db=float("inf"))
    out2, _ = ch(z, snr_db=float("inf"))
    assert snr == float("inf")
    assert torch.equal(out1, out2)  # no stochastic component


def test_channel_has_no_parameters():
    assert sum(p.numel() for p in AWGNChannel().parameters()) == 0


def test_custom_snr_range_is_respected():
    ch = AWGNChannel(snr_db_min=-20.0, snr_db_max=-15.0)
    z = torch.randn(2, 8, 4, 4)
    snrs = [ch(z)[1] for _ in range(50)]
    assert all(-20.0 <= s <= -15.0 for s in snrs)
    assert min(snrs) < -15.5  # actually samples the range, not a constant
