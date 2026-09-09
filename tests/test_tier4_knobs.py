"""Unit tests for the Tier-4 knobs: conv aux head (E5), SWA (E6), KD-SNR gate
(E7), SAM (E8/H7), and eval-time K-realization averaging. CPU-only, tiny C."""

import argparse

import pytest
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.swa_utils as swa_utils
from torch.cuda.amp import GradScaler

from train.joint_vib import train_epoch
from eval.snr_sweep import run_pipeline_snr_sweep
from models.vae import VAE
from models.channel import AWGNChannel
from models.classifier import ClassifierA
from models.pipeline import SystemA


def _tiny_pipeline(C=4):
    return SystemA(VAE(latent_channels=C), AWGNChannel(), ClassifierA(latent_channels=C))


def _train_args(**kw):
    defaults = dict(system="A", latent_mask_p=0.0, nc_lambda=0.0,
                    kd_lambda=0.0, kd_T=4.0, kd_snr_gate_db=None,
                    label_smoothing=0.0, sam_rho=0.0, lam=1.0)
    defaults.update(kw)
    return argparse.Namespace(**defaults)


def _loader(n_batches=2, bs=4):
    return [(torch.rand(bs, 3, 64, 64), torch.randint(0, 10, (bs,)))
            for _ in range(n_batches)]


class _ToyTeacher(nn.Module):
    """Stands in for the ResNet-18 teacher: image -> logits."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(3, 10))

    def forward(self, x):
        return self.net(x)


def _run_epoch(pipe, args, teacher=None):
    opt = optim.AdamW(pipe.parameters(), lr=1e-3)
    scaler = GradScaler(enabled=False)
    return train_epoch(pipe, _loader(), opt, scaler, args,
                       torch.device("cpu"), False, beta=0.01, teacher=teacher)


# ── E5: conv aux head on the spatial latent ──────────────────────────────────

def test_conv_aux_head_grads_reach_encoder():
    C = 4
    vae = VAE(latent_channels=C)
    aux = ClassifierA(latent_channels=C, arch="conv_se_gap")
    x = torch.rand(2, 3, 64, 64)
    mu, logvar = vae.encode(x)
    assert mu.shape == (2, C, 4, 4)
    logits = aux(mu)                      # spatial latent in, no flatten
    assert logits.shape == (2, 10)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2]))
    loss.backward()
    enc_grads = [p.grad for p in vae.encoder.parameters() if p.grad is not None]
    assert enc_grads and any(g.abs().sum() > 0 for g in enc_grads)


def test_linear_aux_head_takes_spatial_mu():
    C = 4
    head = nn.Sequential(nn.Flatten(), nn.Linear(C * 4 * 4, 10))
    assert head(torch.rand(2, C, 4, 4)).shape == (2, 10)


# ── E7: KD-SNR gate ──────────────────────────────────────────────────────────

def test_kd_gate_zeroes_kd_below_gate():
    pipe = _tiny_pipeline().train()
    # Gate above the training SNR range (U(-10,20)) -> every batch gated.
    args = _train_args(kd_lambda=1.0, kd_snr_gate_db=100.0)
    tr = _run_epoch(pipe, args, teacher=_ToyTeacher())
    assert tr[6] == 0.0                   # train_kd


def test_kd_applied_when_gate_off_or_below_range():
    for gate in (None, -100.0):
        pipe = _tiny_pipeline().train()
        args = _train_args(kd_lambda=1.0, kd_snr_gate_db=gate)
        tr = _run_epoch(pipe, args, teacher=_ToyTeacher())
        assert tr[6] > 0.0


# ── H7: SAM two-pass update ──────────────────────────────────────────────────

def test_sam_step_updates_params_finitely():
    pipe = _tiny_pipeline().train()
    before = [p.clone() for p in pipe.classifier.parameters()]
    tr = _run_epoch(pipe, _train_args(sam_rho=0.05))
    after = list(pipe.classifier.parameters())
    assert all(torch.isfinite(p).all() for p in after)
    assert any(not torch.equal(b, a) for b, a in zip(before, after))
    assert torch.isfinite(torch.tensor(tr[0]))


# ── E6: SWA averaging + BN recalibration + drop-in checkpoint format ─────────

def test_swa_average_and_dropin_state_dict():
    pipe = _tiny_pipeline().train()
    swa_model = swa_utils.AveragedModel(pipe)
    swa_model.update_parameters(pipe)
    with torch.no_grad():
        for p in pipe.parameters():
            p.add_(1.0)
    swa_model.update_parameters(pipe)
    # Average of w and w+1 is w+0.5.
    p_now = next(pipe.parameters())
    p_avg = next(swa_model.module.parameters())
    assert torch.allclose(p_avg, p_now - 0.5, atol=1e-6)

    # BN recalibration over an (x, y) loader must run through the pipeline.
    swa_utils.update_bn(_loader(), swa_model)

    # The saved format is the inner module's plain state_dict — must load into
    # a freshly built SystemA (what eval/snr_sweep.py and runtime/ construct).
    fresh = _tiny_pipeline()
    fresh.load_state_dict(swa_model.module.state_dict())


# ── eval: K-realization averaging ────────────────────────────────────────────

def test_k_realization_sweep_shapes():
    pipe = _tiny_pipeline().eval()
    loader = _loader(n_batches=1, bs=4)
    rows = run_pipeline_snr_sweep(pipe, loader, torch.device("cpu"), "A", 4,
                                  n_realizations=2)
    assert len(rows) == 10                # full SNR sweep
    assert all(0.0 <= r["accuracy"] <= 1.0 for r in rows)


def test_k_realization_rejected_for_system_B():
    with pytest.raises(ValueError):
        run_pipeline_snr_sweep(None, [], torch.device("cpu"), "B", 4,
                               n_realizations=2)
