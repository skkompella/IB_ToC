#!/usr/bin/env python3
"""LEO-pass demo: 2-D (C, K) link adaptation over a simulated satellite pass.

Simulates a low-Earth-orbit pass over a ground station: the channel SNR follows
the slant-range profile of the pass (worst at the horizon, best at zenith). At
each time step the transmitter must fit one image into a fixed symbol budget
``B_avail`` and picks a 2-D operating point (C, K):

  C — latent bottleneck width, from the trained checkpoint library
      (one transmission = C x 4 x 4 = 16*C real channel symbols)
  K — number of repetitions of the latent; the receiver averages the K noisy
      copies before classifying (maximum-ratio combining, +10log10(K) dB
      effective SNR)

subject to ``16 * C * K <= B_avail``. Plain English: ``B_avail`` is the
per-image transmit budget — how many channel uses the radio may spend on one
image (physically, the time x bandwidth product available before the next
image arrives). B_avail=512 affords e.g. C=32 sent once, C=8 sent 4x, or C=4
sent 8x; the policy picks whichever split is predicted to classify best at the
current SNR (prediction = measured K=1 val accuracy curves at the MRC
effective SNR). Reported accuracy is MEASURED by running real MRC inference at
the chosen point — the prediction is used only for selection.

Baselines evaluated on the same images each step: the 1-D max-C rule (widest
latent that fits, K=1) and fixed (C, K=1) designs.

Usage
-----
Headline scenario (B_avail=512, clean pass, EuroSAT val):
    python3 runtime/leo_demo.py

Companion scenarios:
    python3 runtime/leo_demo.py --B_avail 2048 \\
        --fig_path results/plots/fig_leo_pass_demo_B2048.png
    python3 runtime/leo_demo.py --jam_window 240 360 --jam_depth_db 15 \\
        --fig_path results/plots/fig_leo_pass_demo_jam.png

Digital baseline over the same pass (per-image WebP at the best quality that
fits the step's capacity bit budget, classified by the clean-input teacher):
    python3 runtime/leo_demo.py --split test --digital \
        --scenario_tag B512_z-8.0dB_test_digital \
        --fig_path results/plots/fig_leo_pass_demo_test_digital.png

Re-render the figure from an existing pass CSV (no GPU / no inference):
    python3 runtime/leo_demo.py --replot results/leo_pass/leo_pass_B512_z-8.0dB.csv
"""
import argparse
import csv
import math
import os
import sys

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from runtime.link_adaptive import (  # noqa: E402
    LinkStateMonitor, BottleneckLibrary, LinkAdaptiveSystem,
    AccuracyTable, CKPolicy, SUPPORTED_C, LATENT_POSITIONS,
    default_ckpt_template,
)

# Publication figure style (matches eval/plot_val_figures.py)
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 17,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "pdf.fonttype": 42,   # embed TrueType outlines, not Type 3 bitmap (IEEE PDF eXpress requirement)
})

R_EARTH_KM = 6371.0


# ── Pass geometry (pure functions, unit-tested) ──────────────────────────────

def slant_range_km(elev_deg, h_km, R_km=R_EARTH_KM):
    """Ground-station-to-satellite slant range at a given elevation angle.

    d(theta) = sqrt((R+h)^2 - R^2 cos^2 theta) - R sin theta;  d(90 deg) = h.
    """
    elev = np.radians(np.asarray(elev_deg, dtype=float))
    Rh = R_km + h_km
    return np.sqrt(Rh ** 2 - (R_km * np.cos(elev)) ** 2) - R_km * np.sin(elev)


def pass_elevation_deg(n_steps, min_elev_deg=10.0, h_km=550.0, R_km=R_EARTH_KM):
    """Elevation profile of an overhead pass (max elevation = 90 deg).

    The satellite's Earth-central angle psi is swept linearly (constant orbital
    rate, Earth rotation ignored) between +/- psi_max, where psi_max is the
    central angle at which the elevation drops to min_elev_deg:

        psi_max = arccos(R/(R+h) * cos theta_min) - theta_min

    Elevation from central angle: elev = atan2(cos psi - R/(R+h), sin |psi|).
    Returns a symmetric array: min_elev at the endpoints, 90 deg at the center.
    """
    theta_min = math.radians(min_elev_deg)
    ratio = R_km / (R_km + h_km)
    psi_max = math.acos(ratio * math.cos(theta_min)) - theta_min
    psi = np.linspace(-psi_max, psi_max, int(n_steps))
    elev = np.arctan2(np.cos(psi) - ratio, np.sin(np.abs(psi)))
    return np.degrees(elev)


def snr_profile_db(elev_deg, h_km, snr_zenith_db, R_km=R_EARTH_KM):
    """Free-space-path-loss SNR profile relative to zenith.

    snr(theta) = snr_zenith - 20 log10(d(theta) / d(90 deg));  d(90 deg) = h.
    """
    d = slant_range_km(elev_deg, h_km, R_km)
    return snr_zenith_db - 20.0 * np.log10(d / h_km)


def apply_jamming(snr_db, t_s, jam_window, jam_depth_db):
    """Subtract jam_depth_db inside the half-open window [t0, t1).

    Returns (snr_out, jam_active_mask). jam_window=None is a no-op.
    """
    snr = np.array(snr_db, dtype=float)
    t = np.asarray(t_s, dtype=float)
    if jam_window is None:
        return snr, np.zeros(t.shape, dtype=bool)
    t0, t1 = jam_window
    mask = (t >= t0) & (t < t1)
    snr[mask] -= jam_depth_db
    return snr, mask


# ── CLI ──────────────────────────────────────────────────────────────────────

def build_args():
    p = argparse.ArgumentParser(
        description="LEO-pass demo: 2-D (C, K) link adaptation")
    # Data / checkpoints
    p.add_argument("--dataset", default="eurosat",
                   help="dataset name from data.registry (default eurosat)")
    p.add_argument("--ckpt_dir", default=os.path.join(_ROOT, "checkpoints"))
    p.add_argument("--ckpt_tag", default="kd1.0T2_snrext20",
                   help="checkpoint-family tag (template built via "
                        "default_ckpt_template with the dataset slug)")
    p.add_argument("--ckpt_template", default=None,
                   help="full checkpoint filename template with {C}; "
                        "overrides --ckpt_tag")
    p.add_argument("--acc_table_dir",
                   default=os.path.join(
                       _ROOT, "results", "tier1", "eurosat_kd1.0T2_snrext20"),
                   help="dir with the measured K=1 val sweep CSVs per C")
    p.add_argument("--acc_table_template", default=None,
                   help="CSV filename template with {C}; default derives from "
                        "--dataset: eval_A_{slug}C{C}_beta0.01_val.csv")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=0)
    # Link / scenario
    p.add_argument("--B_avail", type=int, default=512,
                   help="per-image symbol budget (channel uses per image)")
    p.add_argument("--h_km", type=float, default=550.0)
    p.add_argument("--min_elev_deg", type=float, default=10.0)
    p.add_argument("--pass_duration_s", type=float, default=600.0)
    p.add_argument("--n_steps", type=int, default=60)
    p.add_argument("--snr_zenith_db", type=float, default=-8.0)
    p.add_argument("--jam_window", type=float, nargs=2, default=None,
                   metavar=("T0", "T1"),
                   help="jamming window [T0, T1) in seconds (off by default)")
    p.add_argument("--jam_depth_db", type=float, default=15.0)
    # Policy / baselines
    p.add_argument("--k_max", type=int, default=32)
    p.add_argument("--fixed_C", type=int, nargs="+", default=[128, 8],
                   help="fixed (C, K=1) baseline widths")
    # Run control / outputs
    p.add_argument("--batches_per_step", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_steps", type=int, default=None, help="debug cap")
    p.add_argument("--scenario_tag", default=None,
                   help="output tag; default B{B_avail}_z{snr_zenith}dB[_jam]")
    p.add_argument("--out_dir", default=os.path.join(_ROOT, "results", "leo_pass"))
    p.add_argument("--fig_path",
                   default=os.path.join(_ROOT, "results", "plots",
                                        "fig_leo_pass_demo.png"))
    p.add_argument("--digital", action="store_true",
                   help="also run the separated digital baseline each step: "
                        "per-image WebP at the highest quality whose bit count "
                        "fits the step's channel budget, decoded and classified "
                        "by the clean-input teacher; undelivered images score "
                        "chance (eval/practical_separation.py accounting)")
    p.add_argument("--digital_channel", choices=["capacity", "dvbs2x"],
                   default="capacity",
                   help="bits per real channel use for --digital: ideal "
                        "0.5*log2(1+snr) (capacity) or the DVB-S2X ACM "
                        "threshold model (dvbs2x)")
    p.add_argument("--replot", default=None,
                   help="path to an existing pass CSV: skip inference and "
                        "re-render the figure only")
    return p.parse_args()


# ── Evaluation helpers ───────────────────────────────────────────────────────

def _accuracy(labels, y):
    return float((labels == y.to(labels.device)).float().mean().item())


def _acc_over_batches(step_batches, run_fn):
    """Mean top-1 accuracy of run_fn(x) -> labels over the step's batches."""
    correct, n = 0, 0
    for x, y in step_batches:
        labels = run_fn(x)
        correct += int((labels == y.to(labels.device)).sum().item())
        n += int(y.numel())
    return correct / n if n else float("nan")


# ── Digital (separated) baseline over the pass ───────────────────────────────

def digital_bit_budget(B_avail, snr_db, channel="capacity"):
    """Bits deliverable in B_avail real channel uses at snr_db.

    capacity: 0.5*log2(1+snr) bits per real use (ideal code).
    dvbs2x:   spectral efficiency of the highest DVB-S2X MODCOD whose
              threshold <= snr_db, over B_avail/2 complex symbols; 0 if none.
    """
    if channel == "capacity":
        return 0.5 * B_avail * math.log2(1.0 + 10.0 ** (snr_db / 10.0))
    from eval.practical_separation import pick_modcod
    mc = pick_modcod(snr_db)
    return 0.0 if mc is None else (B_avail / 2.0) * mc[2]


def pick_encoding(ladder, bit_budget):
    """Best (q, nbits, data) from a per-image ladder that fits, else None.

    Prefers lossless, then the largest stream (= highest lossy quality).
    """
    fit = [e for e in ladder if e[1] <= bit_budget]
    if not fit:
        return None
    return max(fit, key=lambda e: (e[0] == "lossless", e[1]))


class DigitalBaseline:
    """Per-image WebP ladder + clean-input teacher, evaluated per pass step."""

    def __init__(self, dataset, batches, device, channel="capacity"):
        from eval.practical_separation import (
            QUALITIES, TEACHERS, t2p, p2t)
        from models.classifier import build_classifier_B
        from data.registry import DATASET_META
        import io
        from PIL import Image
        if dataset not in TEACHERS:
            raise ValueError(f"--digital needs a teacher for {dataset}; "
                             f"available: {sorted(TEACHERS)}")
        self.channel = channel
        self.device = device
        self._p2t, self._Image, self._io = p2t, Image, io
        n_cls = DATASET_META[dataset]["num_classes"]
        self.chance = 1.0 / n_cls
        self.teacher = build_classifier_B(num_classes=n_cls,
                                          pretrained=False).to(device)
        st = torch.load(os.path.join(_ROOT, TEACHERS[dataset]),
                        map_location=device, weights_only=True)
        self.teacher.load_state_dict(st["state_dict"])
        self.teacher.eval()
        # Encode every image once at the full quality ladder.
        self.ladders = []   # one list per batch: [[(q, nbits, bytes), ...], ...]
        q95_bits, min_bits = [], []
        for x, _ in batches:
            rows = []
            for img in x:
                pil = t2p(img)
                row = []
                for q in QUALITIES:
                    b = io.BytesIO()
                    if q == "lossless":
                        pil.save(b, format="WEBP", lossless=True, quality=100)
                    else:
                        pil.save(b, format="WEBP", quality=q)
                    row.append((q, b.getbuffer().nbytes * 8, b.getvalue()))
                rows.append(row)
                q95_bits.append([e[1] for e in row if e[0] == 95][0])
                min_bits.append(min(e[1] for e in row))
            self.ladders.append(rows)
        self.q95_avg_bits = float(np.mean(q95_bits))
        self.min_bits = int(min(min_bits))

    def step(self, step_batch_ids, batches, B_avail, snr_db):
        """Evaluate one pass step. Returns a dict of CSV fields."""
        budget = digital_bit_budget(B_avail, snr_db, self.channel)
        hits, n_del, n_img, used_q = 0, 0, 0, []
        for bi in step_batch_ids:
            _, y = batches[bi]
            recons, idx = [], []
            for i, ladder in enumerate(self.ladders[bi]):
                e = pick_encoding(ladder, budget)
                if e is None:
                    continue
                im = self._Image.open(self._io.BytesIO(e[2]))
                im.load()
                recons.append(self._p2t(im))
                idx.append(i)
                used_q.append(e[0])
            n_img += int(y.numel())
            n_del += len(recons)
            if recons:
                with torch.no_grad():
                    xr = torch.stack(recons).to(self.device)
                    yr = y[torch.tensor(idx)].to(self.device)
                    hits += int((self.teacher(xr).argmax(1) == yr).sum().item())
        acc = (hits + (n_img - n_del) * self.chance) / n_img if n_img else float("nan")
        qmode = max(set(used_q), key=used_q.count) if used_q else ""
        return {
            "digital_bits": round(budget, 2),
            "digital_delivered_frac": round(n_del / n_img, 6) if n_img else "",
            "digital_q_mode": qmode,
            "digital_acc": round(acc, 6),
            # budget multiple needed to carry the 97%-quality (q=95) stream
            "digital_x_to_q95": round(self.q95_avg_bits / budget, 1) if budget > 0 else "",
        }


def run_demo(args):
    from data.registry import get_loaders, dataset_slug  # heavy import, lazy

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    # Data: materialize the split once, deterministic order (loaders shuffle=False)
    _, val_dl, test_dl = get_loaders(
        args.dataset, data_root=args.data_root, batch_size=args.batch_size,
        num_workers=args.num_workers)
    loader = val_dl if args.split == "val" else test_dl
    batches = [(x, y) for x, y in loader]
    n_images = sum(int(y.numel()) for _, y in batches)

    digital = None
    if args.digital:
        digital = DigitalBaseline(args.dataset, batches, device,
                                  channel=args.digital_channel)
        print(f"digital baseline ({args.digital_channel}): WebP q=95 averages "
              f"{digital.q95_avg_bits:.0f} bits/image on this split; smallest "
              f"stream {digital.min_bits} bits")

    # Runtime pieces
    slug = dataset_slug(args.dataset)
    ckpt_template = args.ckpt_template or default_ckpt_template(
        args.ckpt_tag, args.dataset)
    acc_template = args.acc_table_template or (
        f"eval_A_{slug}C{{C}}_beta0.01_val.csv")
    monitor = LinkStateMonitor(on_infeasible="none")
    library = BottleneckLibrary(args.ckpt_dir, device,
                                ckpt_template=ckpt_template)
    system = LinkAdaptiveSystem(library, monitor)
    table = AccuracyTable.from_csv_dir(args.acc_table_dir, acc_template)
    policy = CKPolicy(table, k_max=args.k_max)

    # Scenario
    n_steps = args.n_steps if args.max_steps is None else min(
        args.n_steps, args.max_steps)
    t = np.linspace(0.0, args.pass_duration_s, args.n_steps)[:n_steps]
    elev = pass_elevation_deg(args.n_steps, args.min_elev_deg,
                              args.h_km)[:n_steps]
    slant = slant_range_km(elev, args.h_km)
    snr_clean = snr_profile_db(elev, args.h_km, args.snr_zenith_db)
    snr, jam_mask = apply_jamming(snr_clean, t, args.jam_window,
                                  args.jam_depth_db)

    print(f"device={device}  dataset={args.dataset}  split={args.split} "
          f"({n_images} images)  B_avail={args.B_avail}  "
          f"snr range=[{snr.min():.1f}, {snr.max():.1f}] dB  "
          f"ckpt_template={ckpt_template}")

    bps = args.batches_per_step
    rows = []
    for ti in range(n_steps):
        torch.manual_seed(args.seed + 1000 * ti)  # deterministic channel noise
        step_ids = [(ti * bps + j) % len(batches) for j in range(bps)]
        step_batches = [batches[bi] for bi in step_ids]
        snr_t = float(snr[ti])
        row = {
            "t_s": float(t[ti]),
            "elevation_deg": float(elev[ti]),
            "slant_range_km": float(slant[ti]),
            "snr_db": snr_t,
            "jam_active": int(jam_mask[ti]),
            "B_avail": args.B_avail,
        }

        # 2-D (C, K) policy
        sel = policy.select(args.B_avail, snr_t)
        if sel is None:
            row.update({"ck_C": "", "ck_K": "", "ck_symbols": "",
                        "ck_pred_acc": "", "ck_acc": ""})
        else:
            acc = _acc_over_batches(
                step_batches,
                lambda x: system.infer_ck(
                    x, sel["C"], sel["K"], snr_db=snr_t)["labels"])
            row.update({"ck_C": sel["C"], "ck_K": sel["K"],
                        "ck_symbols": sel["symbols"],
                        "ck_pred_acc": round(sel["pred_acc"], 6),
                        "ck_acc": round(acc, 6)})

        # 1-D max-C baseline (K=1)
        maxc = monitor.select(args.B_avail)
        if maxc is None:
            row.update({"maxc_C": "", "maxc_symbols": "", "maxc_acc": ""})
        else:
            acc = _acc_over_batches(
                step_batches,
                lambda x: system.infer(
                    x, args.B_avail, snr_db=snr_t)["labels"])
            row.update({"maxc_C": maxc,
                        "maxc_symbols": monitor.symbols_for(maxc),
                        "maxc_acc": round(acc, 6)})

        # Fixed (C, K=1) baselines
        for C in args.fixed_C:
            feasible = C * LATENT_POSITIONS <= args.B_avail
            row[f"fixedC{C}_feasible"] = int(feasible)
            if feasible:
                acc = _acc_over_batches(
                    step_batches,
                    lambda x, C=C: system.infer_ck(
                        x, C, 1, snr_db=snr_t)["labels"])
                row[f"fixedC{C}_acc"] = round(acc, 6)
            else:
                row[f"fixedC{C}_acc"] = ""

        if digital is not None:
            row.update(digital.step(step_ids, batches, args.B_avail, snr_t))

        rows.append(row)
        ck_desc = (f"(C={row['ck_C']},K={row['ck_K']})"
                   if row["ck_C"] != "" else "infeasible")
        ck_acc = (f"{row['ck_acc'] * 100:.1f}%"
                  if row["ck_acc"] != "" else "--")
        mx_acc = (f"{row['maxc_acc'] * 100:.1f}%"
                  if row["maxc_acc"] != "" else "--")
        print(f"  [{ti + 1:>3}/{n_steps}] t={t[ti]:5.0f}s  "
              f"elev={elev[ti]:4.1f}  snr={snr_t:6.1f} dB  "
              f"ck={ck_desc:>12} acc={ck_acc:>6}  |  "
              f"max-C(C={row['maxc_C']}) acc={mx_acc:>6}"
              + (f"  |  digital {row['digital_bits']:7.1f} bits "
                 f"deliv={row['digital_delivered_frac'] * 100:5.1f}% "
                 f"acc={row['digital_acc'] * 100:5.1f}%"
                 if digital is not None else "")
              + f"{'  [JAM]' if jam_mask[ti] else ''}")

    # Outputs
    tag = args.scenario_tag or (
        f"B{args.B_avail}_z{args.snr_zenith_db}dB"
        + ("_jam" if args.jam_window else ""))
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, f"leo_pass_{tag}.csv")
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved pass log: {csv_path}")
    print(f"loaded bottlenecks (lazy): {sorted(library.loaded())}")

    render_figure(rows, args.fixed_C, args.fig_path)
    return csv_path


# ── Figure ───────────────────────────────────────────────────────────────────

def _col(rows, key, cast=float):
    """Column as np.array with '' -> NaN."""
    out = []
    for r in rows:
        v = r.get(key, "")
        out.append(float("nan") if v == "" or v is None else cast(v))
    return np.asarray(out, dtype=float)


def render_figure(rows, fixed_Cs, fig_path):
    t = _col(rows, "t_s")
    snr = _col(rows, "snr_db")
    elev = _col(rows, "elevation_deg")
    jam = _col(rows, "jam_active")
    B_avail = int(_col(rows, "B_avail")[0])

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 11), sharex=True)

    def shade_jam(ax):
        if np.nansum(jam) > 0:
            jt = t[jam > 0]
            ax.axvspan(jt.min(), jt.max(), color="red", alpha=0.12, zorder=0)

    # Panel 1 — link state
    ax1.plot(t, snr, color="tab:blue", linewidth=2, label="Channel SNR")
    ax1.set_ylabel("SNR (dB)")
    ax1.grid(True, alpha=0.3)
    shade_jam(ax1)
    ax1b = ax1.twinx()
    ax1b.plot(t, elev, color="gray", linestyle="--", linewidth=1.5,
              label="Elevation")
    ax1b.set_ylabel("Elevation (deg)", color="gray")
    ax1b.tick_params(axis="y", labelcolor="gray")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower center")
    ax1.set_title(f"LEO pass, joint width and repetition selection "
                  f"({B_avail} real channel uses per image)")

    # Panel 2 — selected operating point
    ck_C = _col(rows, "ck_C")
    ck_K = _col(rows, "ck_K")
    maxc_C = _col(rows, "maxc_C")
    ax2.step(t, maxc_C, where="mid", color="lightgray", linewidth=2,
             label="Widest-fit: C")
    ax2.step(t, ck_C, where="mid", color="tab:blue", linewidth=2.5,
             label="Joint policy: C")
    ax2.set_yscale("log", base=2)
    ax2.set_yticks(list(SUPPORTED_C))
    ax2.yaxis.set_major_formatter(ScalarFormatter())
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax2.set_ylabel("Width C")
    ax2.grid(True, alpha=0.3)
    shade_jam(ax2)
    ax2b = ax2.twinx()
    ax2b.step(t, ck_K, where="mid", color="tab:orange", linestyle="--",
              linewidth=2, label="Joint policy: K")
    kvals = sorted(set(int(k) for k in ck_K if not math.isnan(k)))
    if kvals:
        ax2b.set_yticks(kvals)
    ax2b.set_ylabel("Repetitions K", color="tab:orange")
    ax2b.tick_params(axis="y", labelcolor="tab:orange")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3)

    # Panel 3 — measured accuracy
    ax3.plot(t, _col(rows, "ck_acc") * 100, color="tab:blue", linewidth=2.5,
             marker="o", markersize=4, label="Joint policy (C, K)")
    ax3.plot(t, _col(rows, "maxc_acc") * 100, color="tab:green", linewidth=1.8,
             marker="s", markersize=4, label="Widest-fit (K=1)")
    fixed_colors = ["tab:red", "tab:purple", "tab:brown", "tab:pink"]
    for i, C in enumerate(fixed_Cs):
        acc = _col(rows, f"fixedC{C}_acc") * 100
        if np.all(np.isnan(acc)):
            label = f"Fixed C={C} (infeasible)"
        else:
            label = f"Fixed C={C} (K=1)"
        ax3.plot(t, acc, color=fixed_colors[i % len(fixed_colors)],
                 linestyle="--", linewidth=1.5, marker=".", markersize=4,
                 label=label)
    if "digital_acc" in rows[0]:
        ax3.plot(t, _col(rows, "digital_acc") * 100, color="black",
                 linestyle=":", linewidth=2, marker="x", markersize=4,
                 label="Digital (WebP, ideal code)")
    ax3.set_ylabel("Top-1 accuracy (%)")
    ax3.set_xlabel("Time in pass (s)")
    ax3.grid(True, alpha=0.3)
    shade_jam(ax3)
    ax3.legend(loc="lower center", ncol=2)

    fig.tight_layout()
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    pdf_path = os.path.splitext(fig_path)[0] + ".pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {fig_path} (+ {os.path.basename(pdf_path)})")


def replot(csv_path, fig_path):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty pass CSV: {csv_path}")
    fixed_Cs = sorted(
        int(k[len("fixedC"):-len("_acc")]) for k in rows[0]
        if k.startswith("fixedC") and k.endswith("_acc"))
    render_figure(rows, fixed_Cs, fig_path)


def main():
    args = build_args()
    if args.replot:
        replot(args.replot, args.fig_path)
        return
    run_demo(args)


if __name__ == "__main__":
    main()
