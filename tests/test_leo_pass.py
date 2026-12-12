"""LEO-pass demo: 2-D (C, K) policy, MRC combining, and pass geometry.
CPU-only, tiny tensors, no checkpoints, no dataset I/O."""

import math

import numpy as np
import pytest
import torch

from models.channel import AWGNChannel
from models.classifier import ClassifierA
from models.pipeline import SystemA
from models.vae import VAE
from runtime.link_adaptive import (
    AccuracyTable, CKPolicy, CKPT_TEMPLATE, LinkAdaptiveSystem,
    LinkStateMonitor, SNR_INF_X, default_ckpt_template, effective_snr_db,
)
from runtime.leo_demo import (
    apply_jamming, pass_elevation_deg, slant_range_km, snr_profile_db,
)


def tiny_system_a(C=4):
    pipe = SystemA(VAE(latent_channels=C), AWGNChannel(),
                   ClassifierA(latent_channels=C))
    pipe.eval()
    return pipe


# ── effective SNR / template helpers ─────────────────────────────────────────

def test_effective_snr():
    assert effective_snr_db(-20.0, 1) == -20.0
    assert effective_snr_db(-20.0, 10) == pytest.approx(-10.0)
    assert math.isinf(effective_snr_db(float("inf"), 4))


def test_default_ckpt_template():
    # byte-compat with the module constant for the CIFAR default family
    assert default_ckpt_template("jfsparity_betashock") == CKPT_TEMPLATE
    # exact on-disk EuroSAT filename
    assert default_ckpt_template("kd1.0T2_snrext20", "eurosat").format(C=8) == \
        "joint_nohead_A_eurosat_C8_beta0.01_conv_se_gap_kd1.0T2_snrext20.pt"


# ── AccuracyTable ────────────────────────────────────────────────────────────

def test_accuracy_table_interpolation():
    table = AccuracyTable({4: [(-20.0, 0.2), (-10.0, 0.9), (SNR_INF_X, 0.95)]})
    assert table.predict(4, -20.0) == pytest.approx(0.2)
    assert table.predict(4, -10.0) == pytest.approx(0.9)
    assert table.predict(4, -15.0) == pytest.approx(0.55)      # midpoint
    assert table.predict(4, -30.0) == pytest.approx(0.2)       # clamp below
    assert table.predict(4, 100.0) == pytest.approx(0.95)      # clamp above
    assert table.predict(4, float("inf")) == pytest.approx(0.95)
    with pytest.raises(ValueError):
        AccuracyTable({4: [(0.0, 0.5)]})                       # < 2 points


def test_accuracy_table_from_csv_dir(tmp_path):
    for C, accs in ((4, (0.2, 0.9, 0.95)), (8, (0.3, 0.92, 0.96))):
        p = tmp_path / f"eval_A_eurosat_C{C}_beta0.01_val.csv"
        p.write_text("snr_db,accuracy,psnr,ssim\n"
                     f"-20,{accs[0]},nan,nan\n-10,{accs[1]},nan,nan\n"
                     f"inf,{accs[2]},nan,nan\n")
    table = AccuracyTable.from_csv_dir(
        str(tmp_path), "eval_A_eurosat_C{C}_beta0.01_val.csv",
        supported_C=(4, 8))
    assert table.predict(8, float("inf")) == pytest.approx(0.96)
    assert table.predict(4, -20.0) == pytest.approx(0.2)
    with pytest.raises(FileNotFoundError):
        AccuracyTable.from_csv_dir(
            str(tmp_path), "eval_A_eurosat_C{C}_beta0.01_val.csv",
            supported_C=(4, 8, 16))


# ── CKPolicy ─────────────────────────────────────────────────────────────────

def test_ck_policy_candidates_respect_budget():
    table = AccuracyTable({C: [(-20.0, 0.5), (SNR_INF_X, 0.9)]
                           for C in (4, 8, 16, 32)})
    policy = CKPolicy(table, supported_C=(4, 8, 16, 32), k_max=32)
    cands = policy.candidates(512)
    assert all(C * 16 * K <= 512 for C, K, _ in cands)
    assert (4, 8, 512) in cands          # C=4 admits up to K=8 at B=512
    assert (32, 1, 512) in cands
    assert all(K <= 4 for C, K, _ in cands if C == 8)


def test_ck_policy_prefers_repetition_in_deep_noise():
    # Narrow curve rises steeply with SNR; wide curve is flat/poor in noise.
    table = AccuracyTable({
        4:  [(-20.0, 0.15), (-10.0, 0.75), (0.0, 0.95), (SNR_INF_X, 0.95)],
        32: [(-20.0, 0.45), (-10.0, 0.90), (0.0, 0.94), (SNR_INF_X, 0.94)],
    })
    policy = CKPolicy(table, supported_C=(4, 32), k_max=32)
    # Deep noise: C=4 with K=8 reaches snr_eff -20+9 = -11 -> ~0.73 beats
    # C=32 K=1 at -20 (0.45).
    sel = policy.select(512, -20.0)
    assert (sel["C"], sel["K"]) == (4, 8)
    # Moderate SNR: width wins (all candidates near-saturated; ties break
    # toward fewer symbols -> C=4, K=1 at snr 0 gives 0.95 = best).
    sel = policy.select(512, 0.0)
    assert sel["K"] == 1


def test_ck_policy_tiebreak_and_infeasible():
    # Identical flat curves -> all candidates tie -> fewest symbols, smallest C.
    table = AccuracyTable({C: [(-20.0, 0.9), (SNR_INF_X, 0.9)]
                           for C in (4, 8)})
    policy = CKPolicy(table, supported_C=(4, 8), k_max=8)
    sel = policy.select(256, 0.0)
    assert (sel["C"], sel["K"], sel["symbols"]) == (4, 1, 64)
    assert policy.select(63, 0.0) is None


# ── Pass geometry ────────────────────────────────────────────────────────────

def test_pass_geometry():
    assert slant_range_km(90.0, 550.0) == pytest.approx(550.0)
    assert slant_range_km(10.0, 550.0) > 550.0

    elev = pass_elevation_deg(61, min_elev_deg=10.0, h_km=550.0)
    assert elev[0] == pytest.approx(10.0, abs=1e-6)
    assert elev[-1] == pytest.approx(10.0, abs=1e-6)
    assert elev[30] == pytest.approx(90.0, abs=1e-6)           # center = zenith
    assert np.allclose(elev, elev[::-1], atol=1e-9)            # symmetric
    assert np.all(np.diff(elev[:31]) > 0)                      # rise then fall

    snr = snr_profile_db(elev, 550.0, snr_zenith_db=-8.0)
    assert snr[30] == pytest.approx(-8.0)
    assert snr.min() == pytest.approx(snr[0])
    assert np.all(np.diff(snr[:31]) > 0)
    # default scenario spans roughly [-18.4, -8] dB
    assert -19.0 < snr[0] < -17.5


def test_apply_jamming():
    t = np.array([0.0, 100.0, 240.0, 300.0, 359.9, 360.0, 500.0])
    snr = np.full_like(t, -10.0)
    out, mask = apply_jamming(snr, t, (240.0, 360.0), 15.0)
    assert mask.tolist() == [False, False, True, True, True, False, False]
    assert out[2] == pytest.approx(-25.0)
    assert out[0] == pytest.approx(-10.0)
    out2, mask2 = apply_jamming(snr, t, None, 15.0)
    assert not mask2.any() and np.allclose(out2, snr)


# ── forward_mrc ──────────────────────────────────────────────────────────────

def test_forward_mrc_k1_equals_forward():
    pipe = tiny_system_a(C=4)
    x = torch.rand(2, 3, 64, 64)
    torch.manual_seed(7)
    y_ref, mu_ref, _, _ = pipe(x, snr_db=0.0)
    torch.manual_seed(7)
    y_mrc, mu_mrc, _, _ = pipe.forward_mrc(x, snr_db=0.0, n_repeats=1)
    assert torch.allclose(y_ref, y_mrc)
    assert torch.allclose(mu_ref, mu_mrc)


def test_forward_mrc_inf_snr_k_invariant():
    pipe = tiny_system_a(C=4)
    x = torch.rand(2, 3, 64, 64)
    y1, _, _, _ = pipe.forward_mrc(x, snr_db=float("inf"), n_repeats=1)
    y4, _, _, _ = pipe.forward_mrc(x, snr_db=float("inf"), n_repeats=4)
    assert torch.allclose(y1, y4, atol=1e-6)   # all draws clean -> identical


def test_forward_mrc_guards_and_shapes():
    pipe = tiny_system_a(C=4)
    x = torch.rand(2, 3, 64, 64)
    with pytest.raises(ValueError):
        pipe.forward_mrc(x, snr_db=None, n_repeats=4)
    with pytest.raises(ValueError):
        pipe.forward_mrc(x, snr_db=0.0, n_repeats=0)
    y, mu, logvar, snr_used = pipe.forward_mrc(x, snr_db=-10.0, n_repeats=3)
    assert y.shape == (2, 10)
    assert mu.shape == (2, 4, 4, 4)
    assert snr_used == -10.0


# ── snr_sweep --combine wiring ───────────────────────────────────────────────

def test_snr_sweep_combine_wiring():
    from eval.snr_sweep import run_pipeline_snr_sweep

    pipe = tiny_system_a(C=4)
    x = torch.rand(2, 3, 64, 64)
    y = torch.tensor([0, 1])
    loader = [(x, y)]
    results = run_pipeline_snr_sweep(
        pipe, loader, torch.device("cpu"), system="A", C=4,
        n_realizations=2, dataset="eurosat", combine="mrc")
    assert len(results) == 10
    assert all(math.isfinite(r["accuracy"]) for r in results)

    with pytest.raises(ValueError):
        run_pipeline_snr_sweep(pipe, loader, torch.device("cpu"), system="B",
                               C=4, n_realizations=2, combine="mrc")
    with pytest.raises(ValueError):
        run_pipeline_snr_sweep(pipe, loader, torch.device("cpu"), system="A",
                               C=4, n_realizations=2, combine="bogus")


# ── infer_ck accounting ──────────────────────────────────────────────────────

def test_infer_ck_symbols_accounting():
    pipe = tiny_system_a(C=4)

    class StubLibrary:
        device = torch.device("cpu")

        def get(self, C):
            assert C == 4
            return pipe

    system = LinkAdaptiveSystem(StubLibrary(), LinkStateMonitor())
    out = system.infer_ck(torch.rand(2, 3, 64, 64), C=4, K=8, snr_db=-10.0)
    assert out["symbols_used"] == 512
    assert out["K"] == 8
    assert out["labels"].shape == (2,)
    assert out["feasible"] is True


# ── Digital baseline helpers ─────────────────────────────────────────────────

def test_digital_bit_budget_capacity():
    from runtime.leo_demo import digital_bit_budget
    # 0 dB: 0.5*log2(2) = 0.5 bit per real use
    assert math.isclose(digital_bit_budget(512, 0.0), 256.0)
    # -8 dB zenith at B=512: ~54 bits, far below the smallest WebP stream
    assert 50 < digital_bit_budget(512, -8.0) < 60
    assert digital_bit_budget(512, -40.0) > 0.0


def test_digital_bit_budget_dvbs2x_floor():
    from runtime.leo_demo import digital_bit_budget
    assert digital_bit_budget(512, -20.0, "dvbs2x") == 0.0
    assert digital_bit_budget(512, 0.0, "dvbs2x") > 0.0


def test_pick_encoding_prefers_lossless_then_largest():
    from runtime.leo_demo import pick_encoding
    ladder = [(1, 600, b"a"), (50, 900, b"b"), (95, 1500, b"c"),
              ("lossless", 1200, b"d")]
    assert pick_encoding(ladder, 500) is None
    assert pick_encoding(ladder, 700)[0] == 1
    assert pick_encoding(ladder, 1000)[0] == 50
    assert pick_encoding(ladder, 1300)[0] == "lossless"
    assert pick_encoding(ladder, 2000)[0] == "lossless"
