"""From-scratch joint pipeline (deep-JSCC / VIB baseline).

Abandons the two-stage protocol: a randomly-initialized VAE *encoder* and a
ResBlockHead classifier are trained JOINTLY FROM SCRATCH with a VIB-only loss
(CE + beta*KL). No decoder, no reconstruction loss, no pretraining, no head
warmup, no LR schedule.

This is the canonical deep-JSCC / VIB baseline (Alemi 2017, Shao 2022). The
headline number is best val accuracy, to be compared against the 71.5% two-stage
baseline AT MATCHED 20-epoch count.

Path (reused from models/pipeline.py SystemA):
    x -> encoder -> (mu, logvar) -> reparameterize -> z
      -> AWGNChannel (L2 power-norm + AWGN, SNR~U(-10,20)) -> z_noisy
      -> ResBlockHead -> y_hat
KL is computed from the CLEAN (mu, logvar), never from z_noisy.

Usage:
    python train/scratch_joint.py --latent_channels 128 --beta 0.001 --epochs 20 \
        --batch_size 64 --lr 1e-4
"""

import os
import sys
import argparse
import numpy as np

import torch
import torch.optim as optim
from tqdm import tqdm

import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cifar10 import get_cifar10_loaders
from models.vae import VAE
from models.channel import AWGNChannel
from models.classifier import ClassifierA
from models.pipeline import SystemA
from utils.losses import loss_system_A
from utils.metrics import compute_accuracy


def parse_args():
    p = argparse.ArgumentParser(description="From-scratch joint VIB pipeline (deep-JSCC baseline)")
    p.add_argument("--latent_channels", type=int, default=128, choices=[16, 32, 64, 128])
    p.add_argument("--classifier_arch", type=str, default="resblock_head",
                   choices=["flatten_mlp", "conv_se_gap", "cbam_conv", "resblock_head", "gap_linear"],
                   help="ClassifierA architecture trained jointly from scratch.")
    p.add_argument("--beta", type=float, default=0.001, help="IB trade-off (CE + beta*KL)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4, help="flat Adam LR (no schedule)")
    p.add_argument("--weight_decay", type=float, default=0.0,
                   help="AdamW weight decay (0.0 == plain Adam behavior)")
    p.add_argument("--augment", action="store_true",
                   help="train-ONLY data augmentation (RandomCrop+flip); val/test stay clean")
    p.add_argument("--cosine", action="store_true",
                   help="CosineAnnealingLR (T_max=epochs, eta_min=0); off = flat LR")
    p.add_argument("--label_smoothing", type=float, default=0.0,
                   help="CE label smoothing (0.0 = off); flows into loss_system_A")
    p.add_argument("--random_erasing", type=float, default=0.0,
                   help="RandomErasing/Cutout probability on train (needs --augment); 0.0 = off")
    p.add_argument("--save_dir", type=str, default="./checkpoints")
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--wandb_project", type=str, default="IB-ToC")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def train_epoch(pipeline, loader, optimizer, beta, device, label_smoothing=0.0):
    pipeline.train()
    loss_sum = ce_sum = kl_sum = acc_sum = 0.0
    for x, y in tqdm(loader, desc="  train", leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        y_hat, mu, logvar, _ = pipeline(x)              # SNR sampled per batch
        loss, ce, kl = loss_system_A(y_hat, y, mu, logvar, beta,
                                     label_smoothing=label_smoothing)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
        ce_sum += ce
        kl_sum += kl
        acc_sum += compute_accuracy(y_hat.detach(), y)
    n = len(loader)
    # compute_accuracy returns a fraction in [0,1]; report as percent.
    return loss_sum / n, ce_sum / n, kl_sum / n, 100.0 * acc_sum / n


@torch.no_grad()
def val_epoch(pipeline, loader, beta, device, snr_db_eval=float("inf")):
    """Validate at clean SNR (inf) for comparability with the two-stage baseline."""
    pipeline.eval()
    acc_sum = 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        y_hat, mu, logvar, _ = pipeline(x, snr_db=snr_db_eval)
        acc_sum += compute_accuracy(y_hat, y)
    return 100.0 * acc_sum / len(loader)


def main():
    args = parse_args()
    C = args.latent_channels

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    run_name = f"scratch_joint_C{C}_beta{args.beta}_{args.classifier_arch}"
    print(f"Run: {run_name} | Device: {device}")
    print(f"  arch={args.classifier_arch} beta={args.beta} epochs={args.epochs} "
          f"batch={args.batch_size} lr={args.lr} ({'cosine' if args.cosine else 'flat, no schedule'}) | "
          f"weight_decay={args.weight_decay} augment={args.augment} cosine={args.cosine} "
          f"label_smoothing={args.label_smoothing} random_erasing={args.random_erasing} | "
          f"decoder EXCLUDED | random init")

    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=vars(args),
        tags=["SystemA", f"C{C}", f"beta{args.beta}", args.classifier_arch,
              "scratch_joint", "no_decoder"],
    )

    train_dl, val_dl, _ = get_cifar10_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        augment=args.augment,
        random_erasing=args.random_erasing,
    )

    # ── Build pipeline: random-init encoder + ResBlockHead, no decoder used ───
    vae = VAE(latent_channels=C).to(device)
    channel = AWGNChannel().to(device)
    clf = ClassifierA(latent_channels=C, arch=args.classifier_arch).to(device)
    pipeline = SystemA(vae, channel, clf).to(device)

    # Decoder is never used in System A's forward; exclude it from the optimizer
    # so it receives no gradient (it simply rides along, unchanged).
    for p in pipeline.vae.decoder.parameters():
        p.requires_grad_(False)

    # ── Optimizer: single flat-LR Adam over encoder + classifier only ────────
    params = list(pipeline.vae.encoder.parameters()) + list(pipeline.classifier.parameters())
    optimizer = optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0)
                 if args.cosine else None)

    enc_p = sum(p.numel() for p in pipeline.vae.encoder.parameters()) / 1e6
    clf_p = sum(p.numel() for p in pipeline.classifier.parameters()) / 1e6
    print(f"Trainable: encoder {enc_p:.2f}M + classifier {clf_p:.2f}M = {enc_p + clf_p:.2f}M")

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_acc = 0.0
    ckpt_path = os.path.join(args.save_dir, f"{run_name}.pt")

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_ce, tr_kl, tr_acc = train_epoch(pipeline, train_dl, optimizer, args.beta, device,
                                                    label_smoothing=args.label_smoothing)
        val_acc = val_epoch(pipeline, val_dl, args.beta, device)

        print(f"Epoch {epoch:2d}/{args.epochs} | loss={tr_loss:.4f} ce={tr_ce:.4f} "
              f"kl={tr_kl:.4f} train_acc={tr_acc:.1f}% | val_acc={val_acc:.1f}%")

        cur_lr = optimizer.param_groups[0]["lr"]
        wandb.log({
            "epoch": epoch,
            "train/loss": tr_loss,
            "train/ce": tr_ce,
            "train/kl": tr_kl,
            "train/acc": tr_acc,
            "val/acc": val_acc,
            "lr": cur_lr,
        })

        if scheduler is not None:
            scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "state_dict": pipeline.state_dict(),
                "config": {
                    "latent_channels": C,
                    "beta": args.beta,
                    "epochs": args.epochs,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "augment": args.augment,
                    "cosine": args.cosine,
                    "label_smoothing": args.label_smoothing,
                    "random_erasing": args.random_erasing,
                    "batch_size": args.batch_size,
                    "seed": args.seed,
                    "snr_range": [-10.0, 20.0],
                    "arch": args.classifier_arch,
                    "system": "A",
                    "pretrain": False,
                    "decoder_trained": False,
                },
                "epoch": epoch,
                "val_acc": val_acc,
            }, ckpt_path)
            print(f"  -> Saved best checkpoint (val_acc={val_acc:.1f}%) to {ckpt_path}")

    print(f"\nDone. Best val acc: {best_val_acc:.1f}% | Compare to 71.5% baseline "
          f"(matched 20-epoch). Checkpoint: {ckpt_path}")
    wandb.finish()


if __name__ == "__main__":
    main()
