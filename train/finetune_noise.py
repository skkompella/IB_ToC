"""Stage 2: Noise-aware VAE fine-tuning.

Loads a pretrained VAE checkpoint, injects AWGN (snr_db ~ Uniform(-10, 20))
into the forward pass, and fine-tunes with the same MSE + KL loss.

This tests whether reconstruction robustness at low SNR improves when
the compressor is trained with noise in the loop.

Usage:
    python train/finetune_noise.py --latent_channels 128 --epochs 50
    python train/finetune_noise.py --latent_channels 64  --epochs 50

Checkpoint saved to: checkpoints/vae_C{C}_noise_finetuned.pt
"""

import os
import sys
import argparse
import numpy as np

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched
from torch.cuda.amp import autocast, GradScaler

import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cifar10 import get_cifar10_loaders
from models.vae import VAE
from models.channel import AWGNChannel
from utils.losses import vae_loss
from utils.metrics import compute_psnr, compute_ssim
from utils.visualization import make_recon_grid


def parse_args():
    p = argparse.ArgumentParser(description="Stage 2: Noise-aware VAE fine-tuning")
    p.add_argument("--latent_channels", type=int, default=128,
                   choices=[16, 32, 64, 128])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--beta_warmup_epochs", type=int, default=None,
                   help="Epochs to linearly ramp beta 0→beta. Defaults to LR warmup epochs.")
    p.add_argument("--free_bits", type=float, default=0.5,
                   help="Free-bits floor (nats per latent dim) on the KL loss term "
                        "to prevent posterior collapse. 0.0 disables.")
    p.add_argument("--snr_db_min", type=float, default=-10.0)
    p.add_argument("--snr_db_max", type=float, default=20.0)
    p.add_argument("--pretrain_ckpt", type=str, default=None,
                   help="Path to pretrained checkpoint. Defaults to checkpoints/vae_C{C}_pretrained.pt")
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--save_dir", type=str, default="./checkpoints")
    p.add_argument("--wandb_project", type=str, default="IB-ToC")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_amp", action="store_true")
    return p.parse_args()


def train_epoch(model, channel, loader, optimizer, scaler, beta, device, use_amp, free_bits=0.0):
    model.train()
    total_loss = recon_sum = kl_sum = 0.0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            mu, logvar = model.encode(x)
            z = model.reparameterize(mu, logvar)
            z_noisy, _ = channel(z)           # snr_db=None → random per batch
            x_hat = model.decode(z_noisy)
            loss, recon, kl = vae_loss(x_hat, x, mu, logvar, beta, free_bits=free_bits)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        recon_sum += recon.item()
        kl_sum += kl.item()
    n = len(loader)
    return total_loss / n, recon_sum / n, kl_sum / n


@torch.no_grad()
def val_epoch(model, channel, loader, beta, device, snr_db_eval=float("inf")):
    """Evaluate at a fixed SNR (default: inf = clean)."""
    model.eval()
    total_loss = recon_sum = kl_sum = psnr_sum = ssim_sum = 0.0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        mu, logvar = model.encode(x)
        z_noisy, _ = channel(mu, snr_db=snr_db_eval)  # use mu (no sampling) at eval
        x_hat = model.decode(z_noisy)
        loss, recon, kl = vae_loss(x_hat, x, mu, logvar, beta)
        total_loss += loss.item()
        recon_sum += recon.item()
        kl_sum += kl.item()
        psnr_sum += compute_psnr(x_hat, x)
        ssim_sum += compute_ssim(x_hat, x)
    n = len(loader)
    return total_loss / n, recon_sum / n, kl_sum / n, psnr_sum / n, ssim_sum / n


def main():
    args = parse_args()
    C = args.latent_channels

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = not args.no_amp and device.type == "cuda"
    print(f"Device: {device}, AMP: {use_amp}, C={C}")

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Resolve pretrain checkpoint path
    pretrain_ckpt = args.pretrain_ckpt or os.path.join(
        args.save_dir, f"vae_C{C}_pretrained.pt"
    )
    if not os.path.isfile(pretrain_ckpt):
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {pretrain_ckpt}\n"
            f"Run train/pretrain_vae.py --latent_channels {C} first."
        )

    wandb.init(
        project=args.wandb_project,
        name=f"noise_finetune_C{C}",
        config=vars(args),
        tags=["noise_finetuned", f"C{C}"],
    )

    train_dl, val_dl, _ = get_cifar10_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = VAE(latent_channels=C).to(device)
    ckpt = torch.load(pretrain_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    print(f"Loaded pretrained checkpoint from {pretrain_ckpt} "
          f"(epoch {ckpt['config']['epoch']}, PSNR={ckpt['config']['val_psnr']:.2f}dB)")

    channel = AWGNChannel(snr_db_min=args.snr_db_min, snr_db_max=args.snr_db_max).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Warmup in EPOCHS (scheduler.step() is called once per epoch).
    warmup_epochs = min(3, args.epochs // 10)
    warmup_scheduler = lr_sched.LinearLR(optimizer, start_factor=0.01, end_factor=1.0,
                                          total_iters=warmup_epochs)
    cosine_scheduler = lr_sched.CosineAnnealingLR(optimizer,
                                                    T_max=max(1, args.epochs - warmup_epochs))
    scheduler = lr_sched.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )
    scaler = GradScaler(enabled=use_amp)

    # KL (beta) annealing: linearly ramp 0 → beta over beta_warmup_epochs.
    beta_warmup_epochs = (args.beta_warmup_epochs
                          if args.beta_warmup_epochs is not None else warmup_epochs)
    print(f"Beta annealing: 0 → {args.beta} over {beta_warmup_epochs} epochs | "
          f"free_bits={args.free_bits}")

    # Select on clean-SNR val PSNR (maximize), NOT total val_loss: the free-bits floored
    # KL term grows during training, inflating val_loss = recon + beta*KL each epoch even
    # as reconstruction improves. PSNR is the right metric for a reconstruction stage.
    best_val_psnr = float("-inf")
    checkpoint_path = os.path.join(args.save_dir, f"vae_C{C}_noise_finetuned.pt")

    for epoch in range(1, args.epochs + 1):
        cur_beta = args.beta * min(1.0, epoch / max(1, beta_warmup_epochs))
        train_loss, train_recon, train_kl = train_epoch(
            model, channel, train_dl, optimizer, scaler, cur_beta, device, use_amp,
            free_bits=args.free_bits
        )
        # Validate at clean (inf SNR) to track peak reconstruction quality
        val_loss, val_recon, val_kl, val_psnr, val_ssim = val_epoch(
            model, channel, val_dl, args.beta, device, snr_db_eval=float("inf")
        )
        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} recon={train_recon:.4f} kl={train_kl:.4f} | "
            f"val_loss={val_loss:.4f} PSNR={val_psnr:.2f}dB SSIM={val_ssim:.4f} | "
            f"lr={lr_now:.2e} beta={cur_beta:.4f}"
        )

        wandb.log({
            "epoch": epoch,
            "train/loss": train_loss,
            "train/recon": train_recon,
            "train/kl": train_kl,
            "val/loss": val_loss,
            "val/recon": val_recon,
            "val/kl": val_kl,
            "val/psnr_clean": val_psnr,
            "val/ssim_clean": val_ssim,
            "lr": lr_now,
            "beta": cur_beta,
        })

        if epoch % 10 == 0 or epoch == 1:
            x_sample, _ = next(iter(val_dl))
            x_sample = x_sample[:8].to(device)
            with torch.no_grad():
                model.eval()
                mu, logvar = model.encode(x_sample)
                z_noisy, snr_used = channel(mu, snr_db=0.0)  # show 0dB SNR grid
                x_hat_sample = model.decode(z_noisy)
                model.train()
            grid_path = f"results/noise_recon_C{C}_epoch{epoch:03d}_SNR0dB.png"
            make_recon_grid(x_sample, x_hat_sample, n=8, save_path=grid_path)
            wandb.log({"val/noise_recon_grid_0dB": wandb.Image(grid_path)}, step=epoch)

        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            torch.save({
                "state_dict": model.state_dict(),
                "config": {
                    "latent_channels": C,
                    "beta": args.beta,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_psnr": val_psnr,
                    "val_ssim": val_ssim,
                    "snr_range": [args.snr_db_min, args.snr_db_max],
                    "stage": "noise_finetuned",
                },
            }, checkpoint_path)
            print(f"  -> Saved best checkpoint (PSNR={val_psnr:.2f}dB, val_loss={val_loss:.4f})")

    wandb.finish()
    print(f"Fine-tuning complete. Best checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
