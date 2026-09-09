"""Aggregator: delta math and markdown output on synthetic sweep CSVs."""

import csv
import subprocess
import sys
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNRS = ["-20", "-10", "-3", "0", "1", "3", "5", "10", "20", "inf"]


def _write_sweep(path, accs):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr_db", "accuracy", "psnr", "ssim", "bpp_kl", "bpp_dim"])
        for s, a in zip(SNRS, accs):
            w.writerow([s, a, "nan", "nan", 0.1, 0.5])


def test_aggregator_delta_and_markdown(tmp_path):
    results = tmp_path / "results"
    exp = results / "tier1" / "mytag"
    exp.mkdir(parents=True)
    _write_sweep(results / "eval_A_C8_beta0.01_val.csv", [0.20] * 9 + [0.80])
    _write_sweep(exp / "eval_A_C8_beta0.01_val.csv", [0.30] * 9 + [0.85])

    out = tmp_path / "lb"
    r = subprocess.run(
        [sys.executable, os.path.join(REPO, "eval", "aggregate_results.py"),
         "--results_dir", str(results), "--experiments_dir", str(results / "tier1"),
         "--ckpt_dir", str(tmp_path), "--out_prefix", str(out)],
        capture_output=True, text=True, cwd=REPO,
    )
    assert r.returncode == 0, r.stderr

    rows = {row["tag"]: row for row in csv.DictReader(open(str(out) + ".csv"))}
    assert set(rows) == {"baseline", "mytag"}
    assert abs(float(rows["mytag"]["delta_-20"]) - 0.10) < 1e-9
    assert abs(float(rows["mytag"]["delta_inf"]) - 0.05) < 1e-9
    assert rows["baseline"]["delta_inf"] == ""      # baseline has no delta

    md = open(str(out) + ".md").read()
    assert "C=8" in md and "mytag" in md and "+5.0" in md
