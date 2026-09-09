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
from data.registry import get_loaders, dataset_slug, DATASETS, DATASET_META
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
    p.add_argument("--dataset", type=str, default="cifar10", choices=DATASETS,
                   help="cifar10 (64x64, 4x4 latent) or imagenette (128x128, 8x8 "
                        "latent). Non-cifar10 CSVs get a dataset slug in the name.")
    p.add_argument("--n_realizations", type=int, default=1,
                   help="K: average classifier logits over K independent channel "
                        "noise draws per image (System A pipeline mode only). "
                        "Equivalent to repetition coding — uses K x bandwidth, so "
                        "results are written to a separate *_K{K} CSV and must "
                        "never be mixed into headline (K=1) curves.")
    p.add_argument("--combine", type=str, default="logits", choices=["logits", "mrc"],
                   help="How to combine the K realizations (System A, K>1): "
                        "'logits' classifies each noisy copy and averages the K "
                        "logits; 'mrc' averages the K noisy latents before a "
                        "single classify (maximum-ratio combining, +10log10(K) dB "
                        "effective SNR). MRC CSVs get a *_K{K}mrc suffix.")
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
def run_pipeline_snr_sweep(pipeline, test_loader, device, system: str, C: int,
                           n_realizations: int = 1, dataset: str = "cifar10",
                           combine: str = "logits") -> list:
    """Sweep SNR for a trained joint VIB pipeline.

    Returns list of dicts: snr_db, accuracy, psnr, ssim, bpp_kl, bpp_dim
    bpp_dim is constant (from latent dimension); bpp_kl is from the KL term
    (upper-bounds bits needed to represent the latent, per pixel).

    n_realizations > 1 (System A only) is repetition coding at K x bandwidth;
    ``combine`` selects the receiver: "logits" averages classifier logits over
    the K draws, "mrc" averages the K noisy latents before a single classify
    (maximum-ratio combining — +10log10(K) dB effective SNR).
    """
    if combine not in ("logits", "mrc"):
        raise ValueError(f"combine must be 'logits' or 'mrc', got {combine!r}")
    if n_realizations > 1 and system != "A":
        raise ValueError("--n_realizations > 1 (either --combine mode) is only "
                         "supported for System A")
    pipeline.eval()
    meta = DATASET_META[dataset]
    is_iq = meta.get("kind", "image") == "iq"
    if is_iq:
        n_pixels = meta["in_channels"] * meta["seq_len"]  # source dims
        bpp_dim = C * meta["latent_len"] / n_pixels
    else:
        n_pixels = meta["img_size"] ** 2
        bpp_dim = C * meta["latent_hw"] ** 2 / n_pixels
    results = []

    for snr_db in SNR_SWEEP:
        acc_sum = psnr_sum = ssim_sum = kl_nats_sum = 0.0
        n_batches = 0

        for x, y in test_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if system == "A":
                if combine == "mrc" and n_realizations > 1:
                    y_hat, mu, logvar, _ = pipeline.forward_mrc(
                        x, snr_db=snr_db, n_repeats=n_realizations)
                else:
                    y_hat, mu, logvar, _ = pipeline(x, snr_db=snr_db)
                    # In eval mode z = mu (deterministic), so extra draws differ
                    # only in channel noise; at snr=inf all K draws are identical.
                    for _ in range(n_realizations - 1):
                        y_hat_k, _, _, _ = pipeline(x, snr_db=snr_db)
                        y_hat = y_hat + y_hat_k
                    if n_realizations > 1:
                        y_hat = y_hat / n_realizations
            else:
                y_hat, x_hat, mu, logvar, _ = pipeline(x, snr_db=snr_db)
                if not is_iq:
                    # PSNR/SSIM are image-only (SSIM raises on 3-D IQ frames)
                    psnr_sum += compute_psnr(x_hat, x)
                    ssim_sum += compute_ssim(x_hat, x)

            acc_sum += compute_accuracy(y_hat, y)

            # Per-sample KL in nats, summed over latent dims, averaged over batch
            kl_per_sample = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(
                dim=list(range(1, mu.dim())))
            kl_nats_sum += kl_per_sample.mean().item()
            n_batches += 1

        acc    = acc_sum / n_batches
        psnr   = psnr_sum / n_batches if (system == "B" and not is_iq) else float("nan")
        ssim   = ssim_sum / n_batches if (system == "B" and not is_iq) else float("nan")
        bpp_kl = (kl_nats_sum / n_batches) / (math.log(2) * n_pixels)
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


def load_pipeline(ckpt_path, C, system, device, num_classes=10, kind="image"):
    """Load a joint VIB pipeline checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    if kind == "iq":
        from models.vae1d import VAE1d
        vae = VAE1d(latent_channels=C).to(device)
    else:
        vae = VAE(latent_channels=C).to(device)
    channel = AWGNChannel().to(device)

    if system == "A":
        clf = ClassifierA(latent_channels=C, num_classes=num_classes).to(device)
        pipeline = SystemA(vae, channel, clf).to(device)
    else:
        if kind == "iq":
            from models.iq_teacher import build_iq_teacher
            clf = build_iq_teacher(num_classes=num_classes).to(device)
        else:
            clf = build_classifier_B(num_classes=num_classes,
                                     pretrained=False).to(device)
        pipeline = SystemB(vae, channel, clf).to(device)

    pipeline.load_state_dict(ckpt["state_dict"])
    return pipeline


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    C = args.latent_channels
    if (args.mode == "vae"
            and DATASET_META[args.dataset].get("kind", "image") == "iq"):
        raise NotImplementedError(
            "--mode vae (recon grids + PSNR/SSIM sweep) is image-only; "
            "use --mode pipeline for iq datasets.")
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

    train_dl, val_dl, test_split_dl = get_loaders(
        args.dataset,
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

        pipeline = load_pipeline(
            args.checkpoint, C, args.system, device,
            num_classes=DATASET_META[args.dataset]["num_classes"],
            kind=DATASET_META[args.dataset].get("kind", "image"))
        lam_tag = f"_lam{args.lam}" if args.system == "B" else ""
        print(f"\nPipeline SNR sweep: System {args.system}, C={C}, "
              f"beta={args.beta}{lam_tag}")

        K = max(1, args.n_realizations)
        if K > 1:
            receiver = ("latent-averaging MRC" if args.combine == "mrc"
                        else "logit averaging")
            print(f"K-realization combining ({receiver}): {K} channel draws per "
                  f"image ({K}x bandwidth — repetition-coding operating point)")
        results = run_pipeline_snr_sweep(pipeline, test_dl, device, args.system, C,
                                         n_realizations=K, dataset=args.dataset,
                                         combine=args.combine)

        nopretrain_tag = "_nopretrain" if args.no_pretrain else ""
        split_tag = "_val" if getattr(args, "split", "test") == "val" else ""
        k_tag = (f"_K{K}" + ("mrc" if args.combine == "mrc" else "")) if K > 1 else ""
        ds = dataset_slug(args.dataset)
        csv_path = os.path.join(
            args.results_dir,
            f"eval_{args.system}_{ds}C{C}_beta{args.beta}{lam_tag}{nopretrain_tag}{split_tag}{k_tag}.csv",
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
            f"eval_{args.system}_{ds}C{C}_beta{args.beta}{lam_tag}{k_tag}_acc_vs_snr.png",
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
