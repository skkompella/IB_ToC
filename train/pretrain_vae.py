"""Stage 1: VAE pretraining on CIFAR-10.

Trains VAE encoder + decoder with MSE + beta_pretrain * KL loss.
No noise injected — compressor learns clean representations first.

Usage:
    python train/pretrain_vae.py --latent_channels 128 --epochs 100
    python train/pretrain_vae.py --latent_channels 64  --epochs 100
    python train/pretrain_vae.py --latent_channels 32  --epochs 100
    python train/pretrain_vae.py --latent_channels 16  --epochs 100

Checkpoint saved to: checkpoints/vae_C{C}_pretrained.pt
"""

import os
import sys
import math
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched
from torch.cuda.amp import autocast, GradScaler

import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cifar10 import get_cifar10_loaders
from models.vae import VAE
from utils.losses import vae_loss
from utils.metrics import compute_psnr, compute_ssim, compute_accuracy
from utils.visualization import make_recon_grid


def parse_args():
    p = argparse.ArgumentParser(description="Stage 1: VAE pretraining")
    p.add_argument("--latent_channels", type=int, default=128,
                   choices=[4, 8, 16, 32, 64, 128])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--beta_pretrain", type=float, default=1.0)
    p.add_argument("--beta_warmup_epochs", type=int, default=None,
                   help="Epochs to linearly ramp beta 0→beta_pretrain. "
                        "Defaults to the LR warmup epochs.")
    p.add_argument("--free_bits", type=float, default=0.5,
                   help="Free-bits floor (nats per latent dim) on the KL loss term "
                        "to prevent posterior collapse. 0.0 disables.")
    p.add_argument("--aux_cls_weight", type=float, default=0.0,
                   help="Gamma: weight on an auxiliary linear classification probe "
                        "Linear(C*16,10) applied to the clean posterior mean mu. "
                        "L = MSE + beta*KL + gamma*CE(probe(mu), y). Structures the "
                        "latent for class separability without sacrificing recon. "
                        "0.0 = off (plain VAE). The probe is DISCARDED after training; "
                        "when >0 the checkpoint is saved as vae_C{C}_auxcls_pretrained.pt.")
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--save_dir", type=str, default="./checkpoints")
    p.add_argument("--wandb_project", type=str, default="IB-ToC")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_amp", action="store_true", help="Disable AMP/fp16")
    return p.parse_args()


def train_epoch(model, loader, optimizer, scaler, beta, device, use_amp, free_bits=0.0,
                aux_head=None, aux_weight=0.0):
    model.train()
    if aux_head is not None:
        aux_head.train()
    total_loss = recon_sum = kl_sum = aux_ce_sum = aux_acc_sum = 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            x_hat, mu, logvar = model(x)
            loss, recon, kl = vae_loss(x_hat, x, mu, logvar, beta, free_bits=free_bits)
            if aux_head is not None:
                # Linear probe on the CLEAN posterior mean (no sampling, no noise).
                # Gradients flow into the encoder — this is what structures the
                # latent for class separability.
                logits = aux_head(mu.flatten(1))
                aux_ce = F.cross_entropy(logits, y)
                loss = loss + aux_weight * aux_ce
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_params = list(model.parameters())
        if aux_head is not None:
            clip_params += list(aux_head.parameters())
        torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        recon_sum += recon.item()
        kl_sum += kl.item()
        if aux_head is not None:
            aux_ce_sum += aux_ce.item()
            aux_acc_sum += compute_accuracy(logits.detach(), y)
    n = len(loader)
    return (total_loss / n, recon_sum / n, kl_sum / n,
            aux_ce_sum / n, aux_acc_sum / n)


@torch.no_grad()
def val_epoch(model, loader, beta, device, aux_head=None):
    model.eval()
    if aux_head is not None:
        aux_head.eval()
    total_loss = recon_sum = kl_sum = psnr_sum = ssim_sum = aux_acc_sum = 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x_hat, mu, logvar = model(x)  # reparameterize returns mu during eval
        loss, recon, kl = vae_loss(x_hat, x, mu, logvar, beta)
        total_loss += loss.item()
        recon_sum += recon.item()
        kl_sum += kl.item()
        psnr_sum += compute_psnr(x_hat, x)
        ssim_sum += compute_ssim(x_hat, x)
        if aux_head is not None:
            aux_acc_sum += compute_accuracy(aux_head(mu.flatten(1)), y)
    n = len(loader)
    return (total_loss / n, recon_sum / n, kl_sum / n, psnr_sum / n, ssim_sum / n,
            aux_acc_sum / n)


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

    use_aux = args.aux_cls_weight > 0.0
    run_name = f"pretrain_C{C}_auxcls" if use_aux else f"pretrain_C{C}"
    run_tags = ["pretrain", f"C{C}"] + (["auxcls"] if use_aux else [])
    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=vars(args),
        tags=run_tags,
    )

    train_dl, val_dl, _ = get_cifar10_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = VAE(latent_channels=C).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"VAE parameters: {n_params:.1f}M")
    wandb.config.update({"n_params_M": n_params})

    # Auxiliary linear classification probe on the clean posterior mean (discarded
    # after training). gamma=args.aux_cls_weight; off when 0.0.
    aux_head = nn.Linear(C * 4 * 4, 10).to(device) if use_aux else None
    if use_aux:
        print(f"Auxiliary classification probe ENABLED: Linear({C*4*4}, 10), "
              f"gamma={args.aux_cls_weight}")

    opt_params = list(model.parameters())
    if use_aux:
        opt_params += list(aux_head.parameters())
    optimizer = optim.AdamW(opt_params, lr=args.lr, weight_decay=args.weight_decay)
    # Warmup is in EPOCHS (not steps). scheduler.step() is called once per epoch,
    # so milestones must also be in epoch units.
    warmup_epochs = min(5, args.epochs // 10)  # 5 epochs warmup (or 10% of total)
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

    # KL (beta) annealing: linearly ramp 0 → beta_pretrain over beta_warmup_epochs.
    beta_warmup_epochs = (args.beta_warmup_epochs
                          if args.beta_warmup_epochs is not None else warmup_epochs)
    print(f"Beta annealing: 0 → {args.beta_pretrain} over {beta_warmup_epochs} epochs | "
          f"free_bits={args.free_bits}")

    # Select on val PSNR (maximize), NOT total val_loss: with a healthy (free-bits
    # floored) latent the KL term grows during training, so val_loss = recon + beta*KL
    # rises every epoch even as reconstruction improves — minimizing it would pick the
    # under-trained first epoch. Reconstruction quality is the right pretraining metric.
    best_val_psnr = float("-inf")
    ckpt_name = f"vae_C{C}_auxcls_pretrained.pt" if use_aux else f"vae_C{C}_pretrained.pt"
    checkpoint_path = os.path.join(args.save_dir, ckpt_name)

    for epoch in range(1, args.epochs + 1):
        cur_beta = args.beta_pretrain * min(1.0, epoch / max(1, beta_warmup_epochs))
        train_loss, train_recon, train_kl, train_aux_ce, train_aux_acc = train_epoch(
            model, train_dl, optimizer, scaler, cur_beta, device, use_amp,
            free_bits=args.free_bits, aux_head=aux_head, aux_weight=args.aux_cls_weight
        )
        val_loss, val_recon, val_kl, val_psnr, val_ssim, val_aux_acc = val_epoch(
            model, val_dl, args.beta_pretrain, device, aux_head=aux_head
        )
        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        aux_str = (f" | aux_ce={train_aux_ce:.4f} aux_acc={train_aux_acc*100:.1f}%"
                   f" val_aux_acc={val_aux_acc*100:.1f}%") if use_aux else ""
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} recon={train_recon:.4f} kl={train_kl:.4f} | "
            f"val_loss={val_loss:.4f} PSNR={val_psnr:.2f}dB SSIM={val_ssim:.4f} | "
            f"lr={lr_now:.2e} beta={cur_beta:.4f}{aux_str}"
        )

        log_dict = {
            "epoch": epoch,
            "train/loss": train_loss,
            "train/recon": train_recon,
            "train/kl": train_kl,
            "val/loss": val_loss,
            "val/recon": val_recon,
            "val/kl": val_kl,
            "val/psnr": val_psnr,
            "val/ssim": val_ssim,
            "lr": lr_now,
            "beta": cur_beta,
        }
        if use_aux:
            log_dict.update({
                "train/aux_ce": train_aux_ce,
                "train/aux_acc": train_aux_acc,
                "val/aux_acc": val_aux_acc,
            })
        wandb.log(log_dict)

        # Log image grid every 10 epochs
        if epoch % 10 == 0 or epoch == 1:
            x_sample, _ = next(iter(val_dl))
            x_sample = x_sample[:8].to(device)
            with torch.no_grad():
                model.eval()
                x_hat_sample, _, _ = model(x_sample)
                model.train()
            grid_path = f"results/recon_C{C}_epoch{epoch:03d}.png"
            make_recon_grid(x_sample, x_hat_sample, n=8, save_path=grid_path)
            wandb.log({f"val/recon_grid": wandb.Image(grid_path)}, step=epoch)

        # Save best checkpoint (highest val PSNR)
        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            torch.save({
                "state_dict": model.state_dict(),
                "config": {
                    "latent_channels": C,
                    "beta_pretrain": args.beta_pretrain,
                    "aux_cls_weight": args.aux_cls_weight,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_psnr": val_psnr,
                    "val_ssim": val_ssim,
                    "val_aux_acc": val_aux_acc if use_aux else None,
                    "snr_range": None,  # no noise during pretraining
                },
            }, checkpoint_path)
            print(f"  -> Saved best checkpoint (PSNR={val_psnr:.2f}dB, val_loss={val_loss:.4f})")

    wandb.finish()
    print(f"Pretraining complete. Best checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
