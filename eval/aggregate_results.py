"""Aggregate SNR-sweep CSVs into a leaderboard (markdown + CSV).

Scans:
  - baseline sweeps:   {results_dir}/eval_{sys}_C{C}_beta{beta}[...]_val.csv
  - experiment sweeps: {experiments_dir}/<tag>/eval_{sys}_C{C}_beta{beta}[...]_val.csv

Each (tag, system, C, beta) becomes one row: accuracy at every SNR point plus
delta vs the baseline row with the same (system, C, beta, lam). Experiment rows
are enriched with the matching checkpoint's config metadata (best epoch,
experiment knobs) when the checkpoint exists.

Usage:
    python3 eval/aggregate_results.py
    python3 eval/aggregate_results.py --split test --experiments_dir results/final_test
"""

import os
import re
import csv
import glob
import argparse

SNR_ORDER = [-20.0, -10.0, -3.0, 0.0, 1.0, 3.0, 5.0, 10.0, 20.0, float("inf")]
SNR_LABEL = {s: ("inf" if s == float("inf") else f"{s:g}") for s in SNR_ORDER}

# eval_A_C128_beta0.01_val.csv / eval_B_C4_beta0.01_lam1.0_nopretrain_val.csv
CSV_RE = re.compile(
    r"eval_(?P<system>[AB])_C(?P<C>\d+)_beta(?P<beta>[\d.]+?)"
    r"(?:_lam(?P<lam>[\d.]+?))?(?P<nopretrain>_nopretrain)?(?P<split>_val)?\.csv$"
)

KNOB_KEYS = ["kd_lambda", "kd_T", "nc_lambda", "latent_mask_p", "snr_db_min", "snr_db_max"]
KNOB_DEFAULTS = {"kd_lambda": 0.0, "kd_T": 4.0, "nc_lambda": 0.0,
                 "latent_mask_p": 0.0, "snr_db_min": -10.0, "snr_db_max": 20.0}


def parse_snr(s):
    s = s.strip()
    return float("inf") if s in ("inf", "Infinity") else float(s)


def load_sweep(path):
    """CSV -> {snr(float): accuracy(float 0..1)}."""
    with open(path) as f:
        return {parse_snr(r["snr_db"]): float(r["accuracy"]) for r in csv.DictReader(f)}


def scan_dir(directory, tag, system_filter=None, split="val"):
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "eval_*.csv"))):
        m = CSV_RE.search(os.path.basename(path))
        if not m:
            continue
        if system_filter and m["system"] != system_filter:
            continue
        if bool(m["split"]) != (split == "val"):   # _val suffix <=> val split
            continue
        row_tag = tag + ("_nopretrain" if m["nopretrain"] else "")
        rows.append({
            "tag": row_tag, "system": m["system"], "C": int(m["C"]),
            "beta": float(m["beta"]), "lam": float(m["lam"]) if m["lam"] else None,
            "path": path, "acc": load_sweep(path),
        })
    return rows


def enrich_from_checkpoint(row, ckpt_dir):
    """Attach config metadata from the run's checkpoint; silent no-op if absent."""
    lam_part = "" if row["lam"] is None else f"_lam{row['lam']:g}"
    name = (f"joint_nohead_{row['system']}_C{row['C']}_beta{row['beta']:g}"
            f"{lam_part}_conv_se_gap_{row['tag']}.pt")
    path = os.path.join(ckpt_dir, name)
    if not os.path.isfile(path):
        return
    try:
        import torch
        cfg = torch.load(path, map_location="cpu", weights_only=True).get("config", {})
    except Exception:
        return
    row["best_epoch"] = cfg.get("epoch")
    row["train_val_acc"] = cfg.get("val_acc")
    for k in KNOB_KEYS:
        row[k] = cfg.get(k)


def knob_summary(row):
    parts = []
    for k in KNOB_KEYS:
        v = row.get(k)
        if v is not None and v != KNOB_DEFAULTS.get(k):
            parts.append(f"{k}={v:g}")
    return " ".join(parts)


def fmt_pct(v):
    return "" if v is None else f"{v * 100:.1f}"


def fmt_delta(v):
    return "" if v is None else f"{v * 100:+.1f}"


def main():
    p = argparse.ArgumentParser(description="Aggregate sweep CSVs into a leaderboard")
    p.add_argument("--results_dir", default="./results")
    p.add_argument("--experiments_dir", default="./results/tier1")
    p.add_argument("--ckpt_dir", default="./checkpoints")
    p.add_argument("--out_prefix", default="./results/leaderboard")
    p.add_argument("--system", default="A", choices=["A", "B", "all"],
                   help="Restrict to one system (default A; 'all' for both).")
    p.add_argument("--split", default="val", choices=["val", "test"],
                   help="Which sweep files to aggregate (val = *_val.csv).")
    args = p.parse_args()
    sysf = None if args.system == "all" else args.system

    rows = scan_dir(args.results_dir, "baseline", sysf, args.split)
    if os.path.isdir(args.experiments_dir):
        for sub in sorted(os.listdir(args.experiments_dir)):
            subdir = os.path.join(args.experiments_dir, sub)
            if os.path.isdir(subdir):
                rows.extend(scan_dir(subdir, sub, sysf, args.split))

    baselines = {(r["system"], r["C"], r["beta"], r["lam"]): r
                 for r in rows if r["tag"] == "baseline"}
    for r in rows:
        base = baselines.get((r["system"], r["C"], r["beta"], r["lam"]))
        r["delta"] = ({s: r["acc"].get(s) - base["acc"][s]
                       for s in base["acc"] if r["acc"].get(s) is not None}
                      if base and r is not base else {})
        if r["tag"] != "baseline":
            enrich_from_checkpoint(r, args.ckpt_dir)

    rows.sort(key=lambda r: (r["system"], r["C"], r["beta"],
                             -(r["acc"].get(float("inf")) or 0.0)))

    # ── machine-readable CSV ────────────────────────────────────────────────
    csv_path = args.out_prefix + ".csv"
    fields = (["tag", "system", "C", "beta", "lam"]
              + [f"acc_{SNR_LABEL[s]}" for s in SNR_ORDER]
              + [f"delta_{SNR_LABEL[s]}" for s in SNR_ORDER]
              + ["best_epoch", "train_val_acc"] + KNOB_KEYS + ["path"])
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            out = {k: r.get(k) for k in ("tag", "system", "C", "beta", "lam",
                                         "best_epoch", "train_val_acc", "path")}
            out.update({k: r.get(k) for k in KNOB_KEYS})
            for s in SNR_ORDER:
                out[f"acc_{SNR_LABEL[s]}"] = r["acc"].get(s)
                out[f"delta_{SNR_LABEL[s]}"] = r["delta"].get(s)
            w.writerow(out)

    # ── markdown leaderboard, grouped per (system, C) ───────────────────────
    md_path = args.out_prefix + ".md"
    md = ["# Leaderboard — val accuracy (%) by SNR (dB)", "",
          f"Baselines from `{args.results_dir}`, experiments from "
          f"`{args.experiments_dir}`. Δ rows are vs the (system, C, β) baseline.", ""]
    for key in sorted({(r["system"], r["C"], r["beta"]) for r in rows}):
        system, C, beta = key
        group = [r for r in rows if (r["system"], r["C"], r["beta"]) == key]
        if len(group) == 1 and group[0]["tag"] == "baseline" and beta != 0.01:
            continue  # skip lone beta-sweep baselines to keep the report tight
        md.append(f"## System {system} — C={C}, β={beta:g}")
        md.append("")
        hdr = "| run | " + " | ".join(SNR_LABEL[s] for s in SNR_ORDER) + " | knobs |"
        md.append(hdr)
        md.append("|" + "---|" * (len(SNR_ORDER) + 2))
        for r in group:
            cells = " | ".join(fmt_pct(r["acc"].get(s)) for s in SNR_ORDER)
            md.append(f"| **{r['tag']}** | {cells} | {knob_summary(r)} |")
            if r["delta"]:
                dcells = " | ".join(fmt_delta(r["delta"].get(s)) for s in SNR_ORDER)
                md.append(f"| Δ vs baseline | {dcells} |  |")
        md.append("")
    with open(md_path, "w") as f:
        f.write("\n".join(md) + "\n")

    print(f"{len(rows)} rows -> {md_path}, {csv_path}")


if __name__ == "__main__":
    main()
