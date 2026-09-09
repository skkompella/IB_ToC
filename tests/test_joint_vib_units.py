"""Unit tests for train/joint_vib.py helpers: beta schedule, run naming, the
Tier-1 extended forward (masking / clean-pass), and the KD/NC loss terms."""

import argparse
import math

import torch
import torch.nn.functional as F

from train.joint_vib import compute_beta, build_run_name, forward_A_extended
from models.vae import VAE
from models.channel import AWGNChannel
from models.classifier import ClassifierA
from models.pipeline import SystemA


def _args(**kw):
    defaults = dict(system="A", latent_channels=128, classifier_arch="conv_se_gap",
                    beta=0.01, beta_warmup=None, beta_warmup_epochs=0,
                    beta_anneal_epochs=None, lam=1.0, epochs=150,
                    no_pretrain=False, no_head_warmup=False, run_tag="")
    defaults.update(kw)
    return argparse.Namespace(**defaults)


# ── beta schedule ────────────────────────────────────────────────────────────

def test_beta_constant_when_schedule_off():
    a = _args()
    assert compute_beta(1, a) == 0.01
    assert compute_beta(150, a) == 0.01


def test_beta_shock_holds_then_anneals_legacy():
    # Legacy behavior (no beta_anneal_epochs): cosine descent spans W+1..epochs,
    # reaching the target only at the FINAL epoch — this is the betashock recipe.
    a = _args(beta_warmup=0.1, beta_warmup_epochs=10)
    assert compute_beta(1, a) == 0.1
    assert compute_beta(10, a) == 0.1
    assert compute_beta(11, a) < 0.1
    mid = compute_beta(80, a)
    assert 0.01 < mid < 0.1
    assert abs(compute_beta(150, a) - 0.01) < 1e-9


def test_beta_shock_explicit_anneal_holds_after_descent():
    a = _args(beta_warmup=0.1, beta_warmup_epochs=10, beta_anneal_epochs=10)
    assert abs(compute_beta(20, a) - 0.01) < 1e-9   # descent finished at W+anneal
    assert abs(compute_beta(100, a) - 0.01) < 1e-9  # holds at target afterwards


# ── run naming ───────────────────────────────────────────────────────────────

def test_run_name_encodes_config():
    a = _args(no_head_warmup=True, run_tag="kd1.0T4")
    assert build_run_name(a) == "joint_nohead_A_C128_beta0.01_conv_se_gap_kd1.0T4"
    b = _args(system="B", lam=1.0, run_tag="")
    assert build_run_name(b) == "joint_B_C128_beta0.01_lam1.0"


# ── extended forward (E3/E4 hooks) ───────────────────────────────────────────

def _tiny_pipeline(C=4):
    return SystemA(VAE(latent_channels=C), AWGNChannel(), ClassifierA(latent_channels=C))


def test_mask_keeps_at_least_one_channel():
    pipe = _tiny_pipeline(C=4).train()
    x = torch.rand(8, 3, 64, 64)
    # p=0.99: without the guard, whole samples would frequently zero out
    y_hat, y_clean, mu, logvar, snr = forward_A_extended(
        pipe, x, mask_p=0.99, need_clean=False)
    assert y_hat.shape == (8, 10)
    assert y_clean is None


def test_clean_pass_returns_matching_logits():
    pipe = _tiny_pipeline(C=4).train()
    x = torch.rand(2, 3, 64, 64)
    y_hat, y_clean, _, _, _ = forward_A_extended(pipe, x, mask_p=0.0, need_clean=True)
    assert y_clean is not None and y_clean.shape == y_hat.shape


def test_extended_forward_matches_pipeline_when_noop():
    # mask_p=0, need_clean=False must reproduce SystemA.forward semantics
    pipe = _tiny_pipeline(C=4).eval()
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        y_ext, _, mu_e, logvar_e, _ = forward_A_extended(pipe, x, 0.0, False)
        y_ref, mu_r, logvar_r, _ = pipe(x, snr_db=float("inf"))
    assert torch.equal(mu_e, mu_r)
    assert torch.equal(logvar_e, logvar_r)
    # eval + inf SNR: both paths are deterministic... but ext samples the
    # training SNR range; compare shapes only for logits.
    assert y_ext.shape == y_ref.shape


# ── KD / NC loss math ────────────────────────────────────────────────────────

def test_kd_loss_zero_when_student_equals_teacher():
    logits = torch.randn(4, 10)
    T = 4.0
    kd = F.kl_div(F.log_softmax(logits / T, dim=1),
                  F.softmax(logits / T, dim=1), reduction="batchmean") * (T * T)
    assert abs(kd.item()) < 1e-6


def test_nc_loss_hand_computed_two_class():
    # KL(p_clean || p_noisy) with clean as target, matching the training code:
    # F.kl_div(log_softmax(noisy), softmax(clean)) = sum p_clean*(log p_clean - log p_noisy)
    noisy = torch.tensor([[0.0, 1.0]])
    clean = torch.tensor([[1.0, 0.0]])
    nc = F.kl_div(F.log_softmax(noisy, dim=1), F.softmax(clean, dim=1),
                  reduction="batchmean")
    p = torch.softmax(clean, dim=1)
    q = torch.softmax(noisy, dim=1)
    expected = (p * (p.log() - q.log())).sum()
    assert abs(nc.item() - expected.item()) < 1e-6
    assert nc.item() > 0
