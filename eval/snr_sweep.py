"""SNR sweep evaluation.

Phase 2 (--mode vae, default):
    Evaluates reconstruction quality (PSNR, SSIM) of a trained VAE across a range
    of fixed SNR values. Can compare pretrained vs noise_finetuned checkpoints.

Phase 3 (--mode pipeline):
    Evaluates a joint VIB pipeline for classification accuracy (and PSNR/SSIM for
    System B) across the same SNR sweep.

Usage — VAE mode:
    python eval/snr_sweep.py \\
        --checkpoint checkpoints/vae_C128_pretrained.pt \\
        --latent_channels 128 --tag pretrained

    python eval/snr_sweep.py \\
        --checkpoint checkpoints/vae_C128_pretrained.pt \\
        --latent_channels 128 --tag pretrained \\
        --compare_with checkpoints/vae_C128_noise_finetuned.pt

Usage — Pipeline mode:
    python eval/snr_sweep.py --mode pipeline --system A \\
        --checkpoint checkpoints/joint_A_C128_beta0.01.pt \\
        --latent_channels 128 --beta 0.01

    python eval/snr_sweep.py --mode pipeline --system B \\
        --checkpoint checkpoints/joint_B_C128_beta0.01_lam1.0.pt \\
        --latent_channels 128 --beta 0.01 --lam 1.0
"""

import os
import sys
import math
import argparse
import csv

import torch

import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cifar10 import get_cifar10_loaders
from models.vae import VAE
from models.channel import AWGNChannel
from models.classifier import ClassifierA, build_classifier_B
from models.pipeline import SystemA, SystemB
from utils.metrics import compute_psnr, compute_ssim, compute_accuracy
from utils.visualization import plot_snr_curve, make_recon_grid


SNR_SWEEP = [-20, -10, -3, 0, 1, 3, 5, 10, 20, float("inf")]


def parse_args():
    p = argparse.ArgumentParser(description="SNR sweep evaluation")
    p.add_argument("--mode", type=str, default="vae", choices=["vae", "pipeline"],
                   help="vae: Phase 2 reconstruction; pipeline: Phase 3 classification")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--latent_channels", type=int, required=True, choices=[4, 8, 16, 32, 64, 128])
    # VAE mode
    p.add_argument("--tag", type=str, default="eval",
                   help="Label for this run (e.g. pretrained, noise_finetuned)")
    p.add_argument("--compare_with", type=str, default=None,
                   help="Optional second checkpoint to overlay on comparison plot")
    p.add_argument("--compare_tag", type=str, default="compare")
    # Pipeline mode
    p.add_argument("--system", type=str, default=None, choices=["A", "B"],
                   help="System A or B (required for --mode pipeline)")
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--no_pretrain", action="store_true",
                   help="Tag output CSV as nopretrain (Stage 3c ablation)")
    # Shared
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--split", type=str, default="test", choices=["test", "val"],
                   help="Evaluation split. 'val' reports validation-split accuracy "
                        "(consistent with training-time val_acc); writes *_val.csv.")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--results_dir", type=str, default="./results")
    p.add_argument("--wandb_project", type=str, default="IB-ToC")
    p.add_argument("--no_wandb", action="store_true")
    return p.parse_args()


# ── Phase 2: VAE reconstruction sweep ─────────────────────────────────────────

@torch.no_grad()
def run_snr_sweep(model, channel, test_loader, device, C):
    """Run PSNR/SSIM sweep over SNR_SWEEP and return results dict."""
    model.eval()
    results = []

    for snr_db in SNR_SWEEP:
        psnr_sum = ssim_sum = 0.0
        n_batches = 0
        for x, _ in test_loader:
            x = x.to(device, non_blocking=True)
            mu, _ = model.encode(x)     # use mu (deterministic) for eval
            z_noisy, _ = channel(mu, snr_db=snr_db)
            x_hat = model.decode(z_noisy)
            psnr_sum += compute_psnr(x_hat, x)
            ssim_sum += compute_ssim(x_hat, x)
            n_batches += 1

        psnr = psnr_sum / n_batches
        ssim = ssim_sum / n_batches
        snr_label = "inf" if math.isinf(snr_db) else str(snr_db)
        results.append({"snr_db": snr_label, "psnr": psnr, "ssim": ssim})
        print(f"  SNR={snr_label:>6} dB: PSNR={psnr:.2f} dB, SSIM={ssim:.4f}")

    return results


def save_csv(results, path):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["snr_db", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved results to {path}")


def load_model(ckpt_path, C, device):
    model = VAE(latent_channels=C).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    return model


def log_image_grids(model, channel, test_loader, device, tag, snr_values, results_dir, wandb_run):
    """Log reconstruction grids at selected SNR values."""
    x_sample, _ = next(iter(test_loader))
    x_sample = x_sample[:8].to(device)

    for snr_db in snr_values:
        with torch.no_grad():
            mu, _ = model.encode(x_sample)
            z_noisy, _ = channel(mu, snr_db=snr_db)
            x_hat = model.decode(z_noisy)
        snr_label = "inf" if math.isinf(snr_db) else f"{snr_db}dB"
        grid_path = os.path.join(results_dir, f"snr_grid_{tag}_SNR{snr_label}.png")
        make_recon_grid(x_sample, x_hat, n=8, save_path=grid_path)
        if wandb_run:
            wandb_run.log({f"eval/recon_grid_{tag}_SNR{snr_label}": wandb.Image(grid_path)})


# ── Phase 3: Pipeline classification sweep ────────────────────────────────────

@torch.no_grad()
def run_pipeline_snr_sweep(pipeline, test_loader, device, system: str, C: int) -> list:
    """Sweep SNR for a trained joint VIB pipeline.

    Returns list of dicts: snr_db, accuracy, psnr, ssim, bpp_kl, bpp_dim
    bpp_dim is constant (from latent dimension); bpp_kl is from the KL term
    (upper-bounds bits needed to represent the latent, per pixel).
    """
    pipeline.eval()
    bpp_dim = C * 4 * 4 / (64 * 64)
    results = []

    for snr_db in SNR_SWEEP:
        acc_sum = psnr_sum = ssim_sum = kl_nats_sum = 0.0
        n_batches = 0

        for x, y in test_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if system == "A":
                y_hat, mu, logvar, _ = pipeline(x, snr_db=snr_db)
            else:
                y_hat, x_hat, mu, logvar, _ = pipeline(x, snr_db=snr_db)
                psnr_sum += compute_psnr(x_hat, x)
                ssim_sum += compute_ssim(x_hat, x)

            acc_sum += compute_accuracy(y_hat, y)

            # Per-sample KL in nats, summed over latent dims, averaged over batch
            kl_per_sample = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=[1, 2, 3])
            kl_nats_sum += kl_per_sample.mean().item()
            n_batches += 1

        acc    = acc_sum / n_batches
        psnr   = psnr_sum / n_batches if system == "B" else float("nan")
        ssim   = ssim_sum / n_batches if system == "B" else float("nan")
        bpp_kl = (kl_nats_sum / n_batches) / (math.log(2) * 64 * 64)
        snr_label = "inf" if math.isinf(snr_db) else str(snr_db)

        results.append({
            "snr_db": snr_label,
            "accuracy": acc,
            "psnr": psnr,
            "ssim": ssim,
            "bpp_kl": bpp_kl,
            "bpp_dim": bpp_dim,
        })

        line = f"  SNR={snr_label:>6} dB: acc={acc*100:.1f}%"
        if system == "B":
            line += f"  psnr={psnr:.2f}dB  ssim={ssim:.4f}"
        line += f"  bpp_kl={bpp_kl:.5f}"
        print(line)

    return results


def save_pipeline_csv(results, path):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    fieldnames = ["snr_db", "accuracy", "psnr", "ssim", "bpp_kl", "bpp_dim"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved pipeline results to {path}")


def load_pipeline(ckpt_path, C, system, device):
    """Load a joint VIB pipeline checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    vae = VAE(latent_channels=C).to(device)
    channel = AWGNChannel().to(device)

    if system == "A":
        clf = ClassifierA(latent_channels=C).to(device)
        pipeline = SystemA(vae, channel, clf).to(device)
    else:
        clf = build_classifier_B(pretrained=False).to(device)
        pipeline = SystemB(vae, channel, clf).to(device)

    pipeline.load_state_dict(ckpt["state_dict"])
    return pipeline


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    C = args.latent_channels
    os.makedirs(args.results_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, C={C}, mode={args.mode}")

    wandb_run = None
    if not args.no_wandb:
        if args.mode == "vae":
            run_name = f"snr_sweep_C{C}_{args.tag}"
            tags = ["snr_sweep", f"C{C}", args.tag]
        else:
            lam_tag = f"_lam{args.lam}" if args.system == "B" else ""
            run_name = f"eval_pipeline_{args.system}_C{C}_beta{args.beta}{lam_tag}"
            tags = ["pipeline_eval", f"System{args.system}", f"C{C}", f"beta{args.beta}"]
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            tags=tags,
        )

    train_dl, val_dl, test_split_dl = get_cifar10_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    # Select the evaluation split. Default 'test' preserves prior behavior; 'val'
    # produces validation-split numbers (consistent with training-time val_acc).
    split = getattr(args, "split", "test")
    test_dl = val_dl if split == "val" else test_split_dl
    print(f"Evaluation split: {split}")

    # ── VAE mode ────────────────────────────────────────────────────────────
    if args.mode == "vae":
        channel = AWGNChannel().to(device)
        model = load_model(args.checkpoint, C, device)

        print(f"\nSNR sweep: {args.tag} (C={C})")
        results = run_snr_sweep(model, channel, test_dl, device, C)

        csv_path = os.path.join(args.results_dir, f"snr_sweep_C{C}_{args.tag}.csv")
        save_csv(results, csv_path)

        log_image_grids(model, channel, test_dl, device, args.tag,
                        snr_values=[20.0, 0.0, -10.0], results_dir=args.results_dir,
                        wandb_run=wandb_run)

        if wandb_run:
            for row in results:
                snr_label = row["snr_db"]
                wandb_run.log({
                    f"sweep_{args.tag}/psnr_SNR{snr_label}": row["psnr"],
                    f"sweep_{args.tag}/ssim_SNR{snr_label}": row["ssim"],
                })

        metric_psnr = {args.tag: [r["psnr"] for r in results]}
        metric_ssim = {args.tag: [r["ssim"] for r in results]}

        if args.compare_with:
            model2 = load_model(args.compare_with, C, device)
            print(f"\nSNR sweep: {args.compare_tag} (C={C})")
            results2 = run_snr_sweep(model2, channel, test_dl, device, C)
            csv_path2 = os.path.join(args.results_dir, f"snr_sweep_C{C}_{args.compare_tag}.csv")
            save_csv(results2, csv_path2)
            metric_psnr[args.compare_tag] = [r["psnr"] for r in results2]
            metric_ssim[args.compare_tag] = [r["ssim"] for r in results2]

        psnr_plot = os.path.join(args.results_dir, f"snr_sweep_C{C}_psnr_comparison.png")
        ssim_plot = os.path.join(args.results_dir, f"snr_sweep_C{C}_ssim_comparison.png")
        plot_snr_curve(SNR_SWEEP, metric_psnr, ylabel="PSNR (dB)",
                       title=f"PSNR vs SNR  (C={C})", save_path=psnr_plot)
        plot_snr_curve(SNR_SWEEP, metric_ssim, ylabel="SSIM",
                       title=f"SSIM vs SNR  (C={C})", save_path=ssim_plot)
        print(f"Saved plots: {psnr_plot}, {ssim_plot}")
        if wandb_run:
            wandb_run.log({"plots/psnr_vs_snr": wandb.Image(psnr_plot),
                           "plots/ssim_vs_snr": wandb.Image(ssim_plot)})

    # ── Pipeline mode ───────────────────────────────────────────────────────
    else:
        if args.system is None:
            raise ValueError("--system {A,B} is required for --mode pipeline")

        pipeline = load_pipeline(args.checkpoint, C, args.system, device)
        lam_tag = f"_lam{args.lam}" if args.system == "B" else ""
        print(f"\nPipeline SNR sweep: System {args.system}, C={C}, "
              f"beta={args.beta}{lam_tag}")

        results = run_pipeline_snr_sweep(pipeline, test_dl, device, args.system, C)

        nopretrain_tag = "_nopretrain" if args.no_pretrain else ""
        split_tag = "_val" if getattr(args, "split", "test") == "val" else ""
        csv_path = os.path.join(
            args.results_dir,
            f"eval_{args.system}_C{C}_beta{args.beta}{lam_tag}{nopretrain_tag}{split_tag}.csv",
        )
        save_pipeline_csv(results, csv_path)

        if wandb_run:
            for row in results:
                snr_label = row["snr_db"]
                log_dict = {
                    f"eval/acc_SNR{snr_label}": row["accuracy"],
                    f"eval/bpp_kl_SNR{snr_label}": row["bpp_kl"],
                }
                if args.system == "B":
                    log_dict[f"eval/psnr_SNR{snr_label}"] = row["psnr"]
                    log_dict[f"eval/ssim_SNR{snr_label}"] = row["ssim"]
                wandb_run.log(log_dict)

        acc_metric = {
            f"System{args.system}_beta{args.beta}": [r["accuracy"] * 100 for r in results]
        }
        acc_plot = os.path.join(
            args.results_dir,
            f"eval_{args.system}_C{C}_beta{args.beta}{lam_tag}_acc_vs_snr.png",
        )
        plot_snr_curve(
            SNR_SWEEP, acc_metric,
            ylabel="Top-1 Accuracy (%)",
            title=f"Accuracy vs SNR  (System {args.system}, C={C}, β={args.beta})",
            save_path=acc_plot,
        )
        print(f"Saved accuracy plot: {acc_plot}")
        if wandb_run:
            wandb_run.log({"plots/acc_vs_snr": wandb.Image(acc_plot)})

    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main()
