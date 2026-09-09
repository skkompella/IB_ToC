#!/usr/bin/env python3
"""Link-adaptive task-oriented communication runtime (System A).

Given a per-transmission bandwidth budget ``B_avail`` (number of channel
symbols available), the transmitter picks an operating point from the trained
bottleneck library, encodes the image, transmits the latent over the AWGN
channel, and the receiver classifies the noisy latent.

The latent is [C, H_z, W_z] = [C, 4, 4], so one transmission occupies
``C * 16`` real channel symbols. Two selection policies are provided:

1-D (``LinkStateMonitor``): widest latent that fits the budget::

    C* = max{ C in SUPPORTED_C : C * 16 <= B_avail }

2-D (``CKPolicy``): jointly picks a width C *and* a repetition count K — the
latent is transmitted K times over independent AWGN draws and the receiver
averages the K noisy latents before classifying (maximum-ratio combining,
+10*log10(K) dB effective SNR — validated in
results/eurosat_deepnoise_receiver_study.csv)::

    (C*, K*) = argmax{ predicted_acc(C, snr + 10log10 K) : C * 16 * K <= B_avail }

where predicted_acc interpolates the measured K=1 accuracy-vs-SNR val curves
(``AccuracyTable``). In deep noise the 2-D policy trades width for repetition
gain; at moderate SNR it reduces to the 1-D rule.

This module is pure inference glue over the already-trained, self-contained
System-A checkpoints (one per C) and adds NO new model / training / data code.
"""
import csv
import math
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
SNR_INF_X = 25.0  # numeric x-position for snr=inf (matches eval/plot_val_figures.py)


def effective_snr_db(snr_db, K):
    """Effective SNR after MRC-combining K repetitions: snr + 10*log10(K).

    Averaging K independent AWGN draws of the same latent cuts the noise power
    by K exactly; the receiver study confirmed the resulting accuracy matches a
    single shot at the boosted SNR to within ~0.3 pp. inf passes through.
    """
    if math.isinf(snr_db):
        return snr_db
    return snr_db + 10.0 * math.log10(K)


def default_ckpt_template(tag, dataset="cifar10"):
    """Dataset-aware System-A checkpoint filename template ({C} placeholder).

    The slug rule mirrors ``data.registry.dataset_slug`` (empty for cifar10,
    ``"{dataset}_"`` otherwise) but is inlined so this module stays importable
    in slim envs without the data-stack dependencies.
    """
    slug = "" if dataset == "cifar10" else f"{dataset}_"
    return f"joint_nohead_A_{slug}C{{C}}_beta0.01_conv_se_gap_{tag}.pt"


class AccuracyTable:
    """Measured K=1 accuracy-vs-SNR curves, one per C, for policy prediction.

    Curves are loaded from the committed SNR-sweep CSVs (columns ``snr_db``
    with 'inf' allowed, and ``accuracy`` as a fraction). ``predict`` linearly
    interpolates in the dB domain with snr=inf mapped to x=25 (the plotting
    convention). Queries outside the measured range are CLAMPED to the nearest
    endpoint — below the -20 dB measurement floor this is optimistic, which is
    only reachable under deep jamming scenarios; document when relevant.
    """

    def __init__(self, curves):
        """curves: {C: iterable of (snr_x, accuracy)} — need not be sorted."""
        self.curves = {
            int(C): sorted((float(x), float(a)) for x, a in pts)
            for C, pts in curves.items()
        }
        for C, pts in self.curves.items():
            if len(pts) < 2:
                raise ValueError(f"curve for C={C} needs >= 2 points, got {len(pts)}")

    @classmethod
    def from_csv_dir(cls, csv_dir, filename_template, supported_C=SUPPORTED_C):
        """Load one CSV per C, e.g. template 'eval_A_eurosat_C{C}_beta0.01_val.csv'."""
        curves = {}
        for C in supported_C:
            path = os.path.join(csv_dir, filename_template.format(C=C))
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"accuracy-table CSV for C={C} not found: {path}")
            pts = []
            with open(path) as f:
                for row in csv.DictReader(f):
                    s = row["snr_db"].strip()
                    x = SNR_INF_X if s == "inf" else float(s)
                    pts.append((x, float(row["accuracy"])))
            curves[C] = pts
        return cls(curves)

    def predict(self, C, snr_db):
        """Interpolated accuracy (fraction) for width C at the given SNR."""
        pts = self.curves[int(C)]
        x = SNR_INF_X if math.isinf(snr_db) else float(snr_db)
        if x <= pts[0][0]:
            return pts[0][1]
        if x >= pts[-1][0]:
            return pts[-1][1]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= x <= x1:
                t = (x - x0) / (x1 - x0)
                return y0 + t * (y1 - y0)
        raise RuntimeError("unreachable: sorted curve interpolation fell through")


class CKPolicy:
    """2-D link adaptation: pick (C, K) maximizing predicted accuracy.

    Feasible set: ``C * positions * K <= B_avail`` with C in ``supported_C``
    and 1 <= K <= ``k_max``. Predicted accuracy for a candidate is the
    AccuracyTable's K=1 curve evaluated at the MRC effective SNR
    ``snr + 10*log10(K)``. Ties break toward fewer symbols, then smaller C.
    """

    def __init__(self, table, supported_C=SUPPORTED_C, k_max=32,
                 positions=LATENT_POSITIONS):
        self.table = table
        self.supported_C = tuple(sorted(supported_C))
        self.k_max = int(k_max)
        self.positions = int(positions)

    def candidates(self, B_avail):
        """All feasible (C, K, symbols) triples under the budget."""
        out = []
        for C in self.supported_C:
            base = C * self.positions
            if base > B_avail:
                continue
            for K in range(1, min(self.k_max, int(B_avail // base)) + 1):
                out.append((C, K, base * K))
        return out

    def select(self, B_avail, snr_db):
        """Best operating point for the budget/SNR, or None if infeasible."""
        cands = self.candidates(B_avail)
        if not cands:
            return None

        def score(cand):
            C, K, symbols = cand
            return (-self.table.predict(C, effective_snr_db(snr_db, K)),
                    symbols, C)

        C, K, symbols = min(cands, key=score)
        return {
            "C": C,
            "K": K,
            "symbols": symbols,
            "pred_acc": self.table.predict(C, effective_snr_db(snr_db, K)),
        }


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

    @torch.no_grad()
    def infer_ck(self, x, C, K, snr_db=None):
        """Run MRC inference at an explicit 2-D operating point (C, K).

        Transmits the width-C latent K times and combines by latent averaging
        (see ``SystemA.forward_mrc``). Uses ``C * 16 * K`` channel symbols.
        The caller is responsible for feasibility (e.g. via ``CKPolicy``).
        """
        pipe = self.library.get(C)
        x = x.to(self.library.device)
        y_hat, _mu, _logvar, snr_used = pipe.forward_mrc(
            x, snr_db=snr_db, n_repeats=K)
        return {
            "C": C,
            "K": int(K),
            "labels": y_hat.argmax(dim=1),
            "logits": y_hat,
            "snr_used": snr_used,
            "symbols_used": self.monitor.symbols_for(C) * int(K),
            "B_avail": None,
            "feasible": True,
        }
