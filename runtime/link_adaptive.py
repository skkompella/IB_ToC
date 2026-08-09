#!/usr/bin/env python3
"""Link-adaptive task-oriented communication runtime (System A).

Given a per-transmission bandwidth budget ``B_avail`` (number of channel
symbols available), the transmitter picks the largest bottleneck width C whose
power-normalized latent fits the budget, encodes the image, sends the latent
over the AWGN channel, and the receiver classifies the noisy latent.

The latent is [C, H_z, W_z] = [C, 4, 4], so it occupies ``C * 16`` real channel
symbols. The link-state monitor selects::

    C* = max{ C in SUPPORTED_C : C * 16 <= B_avail }

This module is pure inference glue over the already-trained, self-contained
System-A checkpoints (one per C) and adds NO new model / training / data code.
"""
import os
import sys

import torch

# --- robust import of the project's pipeline builder -----------------------
# Works from any CWD and degrades to an inline System-A-only builder in a slim
# env that lacks the heavy deps (matplotlib / wandb) imported by eval.snr_sweep.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    from eval.snr_sweep import load_pipeline  # noqa: E402
except Exception:  # pragma: no cover - slim-env fallback
    from models.vae import VAE
    from models.channel import AWGNChannel
    from models.classifier import ClassifierA
    from models.pipeline import SystemA

    def load_pipeline(ckpt_path, C, system, device):
        """Inline System-A-only equivalent of eval.snr_sweep.load_pipeline."""
        if system != "A":
            raise ValueError(
                f"slim-env load_pipeline only supports system 'A', got {system!r}"
            )
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        vae = VAE(latent_channels=C)
        channel = AWGNChannel()
        clf = ClassifierA(latent_channels=C, arch="conv_se_gap")
        pipeline = SystemA(vae, channel, clf)
        pipeline.load_state_dict(ckpt["state_dict"])
        return pipeline.to(device)


# --- constants -------------------------------------------------------------
LATENT_POSITIONS = 16  # H_z * W_z = 4 * 4
SUPPORTED_C = (4, 8, 16, 32, 64, 128)
CKPT_TEMPLATE = "joint_nohead_A_C{C}_beta0.01_conv_se_gap_jfsparity_betashock.pt"


class LinkStateMonitor:
    """Maps a bandwidth budget B_avail (channel symbols) to a bottleneck width C.

    ``select(B_avail) = max{ C in supported_C : C * positions <= B_avail }``.
    If no width fits (``B_avail < min(supported_C) * positions``) the behaviour
    is governed by ``on_infeasible``: ``"error"`` raises ``ValueError`` (default,
    fail-loud) while ``"none"`` returns ``None`` so callers can degrade
    gracefully.
    """

    def __init__(self, supported_C=SUPPORTED_C, positions=LATENT_POSITIONS,
                 on_infeasible="error"):
        if on_infeasible not in ("error", "none"):
            raise ValueError(
                f"on_infeasible must be 'error' or 'none', got {on_infeasible!r}"
            )
        self.supported_C = tuple(sorted(supported_C))
        self.positions = int(positions)
        self.on_infeasible = on_infeasible

    def symbols_for(self, C):
        """Number of channel symbols a width-C latent occupies."""
        return int(C) * self.positions

    def select(self, B_avail):
        """Largest supported C whose latent fits within B_avail symbols."""
        feasible = [C for C in self.supported_C
                    if self.symbols_for(C) <= B_avail]
        if not feasible:
            if self.on_infeasible == "error":
                raise ValueError(
                    f"B_avail={B_avail} too small: need at least "
                    f"{self.symbols_for(self.supported_C[0])} symbols for the "
                    f"smallest bottleneck C={self.supported_C[0]}."
                )
            return None
        return max(feasible)


class BottleneckLibrary:
    """Lazy-loading cache of self-contained System-A pipelines, keyed by C.

    Each width C has its own checkpoint (the conv_se_gap head is C-dependent),
    so the library holds up to ``len(supported_C)`` independent ``SystemA``
    pipelines. Pipelines are built on first request and cached in eval mode.
    """

    def __init__(self, ckpt_dir, device, system="A",
                 ckpt_template=CKPT_TEMPLATE, supported_C=SUPPORTED_C):
        self.ckpt_dir = ckpt_dir
        self.device = device
        self.system = system
        self.ckpt_template = ckpt_template
        self.supported_C = tuple(sorted(supported_C))
        self._cache = {}

    def path_for(self, C):
        if C not in self.supported_C:
            raise ValueError(
                f"C={C} not supported; choose from {self.supported_C}."
            )
        path = os.path.join(self.ckpt_dir, self.ckpt_template.format(C=C))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"checkpoint for C={C} not found: {path}")
        return path

    def get(self, C):
        if C not in self._cache:
            pipe = load_pipeline(self.path_for(C), C, self.system, self.device)
            pipe.eval()
            self._cache[C] = pipe
        return self._cache[C]

    def preload(self, Cs=None):
        for C in (self.supported_C if Cs is None else Cs):
            self.get(C)

    def loaded(self):
        """Set of widths currently resident in the cache (lazy-load proof)."""
        return set(self._cache.keys())


class LinkAdaptiveSystem:
    """Ties the link-state monitor to the bottleneck library for inference."""

    def __init__(self, library, monitor):
        self.library = library
        self.monitor = monitor

    @torch.no_grad()
    def infer(self, x, B_avail, snr_db=None):
        """Adaptively encode/transmit/classify a batch under a link budget.

        Returns a dict describing the selected operating point and the receiver
        decisions. When the budget is infeasible and the monitor is configured
        with ``on_infeasible="none"``, an infeasible result dict is returned
        instead of raising.
        """
        C = self.monitor.select(B_avail)
        if C is None:
            return {
                "C": None, "labels": None, "logits": None, "bpp": None,
                "snr_used": None, "symbols_used": None,
                "B_avail": B_avail, "feasible": False,
            }
        pipe = self.library.get(C)
        x = x.to(self.library.device)
        y_hat, _mu, _logvar, snr_used = pipe(x, snr_db=snr_db)
        labels = y_hat.argmax(dim=1)
        return {
            "C": C,
            "labels": labels,
            "logits": y_hat,
            "bpp": C * LATENT_POSITIONS / 4096.0,
            "snr_used": snr_used,
            "symbols_used": self.monitor.symbols_for(C),
            "B_avail": B_avail,
            "feasible": True,
        }
