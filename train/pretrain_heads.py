"""Stage 3a: Classifier head warm-start (frozen VAE + channel).

Trains each classifier head in isolation with the VAE encoder and decoder
fully frozen. Gives heads a reasonable initialization before joint VIB training.

System A: ClassifierA on noisy latent z_noisy, CE loss only, Adam lr=1e-3
System B: ResNet-18 on reconstructed x_hat,  CE loss only, Adam lr=1e-4

Usage:
    python train/pretrain_heads.py --system A --latent_channels 128
    python train/pretrain_heads.py --system B --latent_channels 128
"""

import os
import sys
import math
import argparse
import numpy as np

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched
from tqdm import tqdm

import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cifar10 import get_cifar10_loaders
from models.vae import VAE
from models.channel import AWGNChannel
from models.classifier import ClassifierA, build_classifier_B
from utils.metrics import compute_accuracy


def parse_args():
    p = argparse.ArgumentParser(description="Stage 3a: Classifier head warmup")
    p.add_argument("--system", type=str, required=True, choices=["A", "B"])
    p.add_argument("--latent_channels", type=int, default=128, choices=[16, 32, 64, 128])
    p.add_argument(
        "--classifier_arch",
        type=str,
        default="conv_se_gap",
        choices=["flatten_mlp", "conv_se_gap", "cbam_conv", "resblock_head"],
        help=(
            "ClassifierA architecture (System A only). "
            "flatten_mlp: baseline flatten+MLP (matches prior implementation). "
            "conv_se_gap: 1x1 conv + squeeze-excite + GAP (lightweight, recommended). "
            "cbam_conv: 3x3 conv + CBAM channel+spatial attention + GAP. "
            "resblock_head: 2x ResNet blocks + GAP (strongest spatial processing)."
        ),
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--snr_db_fixed", type=float, default=10.0,
                   help="Fixed SNR during head warmup (mid-range, stable signal)")
    p.add_argument("--vae_ckpt", type=str, default=None,
                   help="VAE checkpoint. Defaults to checkpoints/vae_C{C}_pretrained.pt")
    p.add_argument("--save_dir", type=str, default="./checkpoints")
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--wandb_project", type=str, default="IB-ToC")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def run_epoch(system, clf, vae, channel, loader, optimizer, device, snr_db, train=True):
    if train:
        clf.train()
    else:
        clf.eval()
    vae.eval()  # always frozen during head warmup

    ce_sum = acc_sum = 0.0
    criterion = torch.nn.CrossEntropyLoss()

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with torch.no_grad():
                mu, _ = vae.encode(x)          # use mu (no sampling) during head warmup
                z_noisy, _ = channel(mu, snr_db=snr_db)
                if system == "B":
                    x_hat = vae.decode(z_noisy)

            if train:
                optimizer.zero_grad(set_to_none=True)

            if system == "A":
                y_hat = clf(z_noisy)
            else:
                y_hat = clf(x_hat)

            loss = criterion(y_hat, y)

            if train:
                loss.backward()
                optimizer.step()

            ce_sum += loss.item()
            acc_sum += compute_accuracy(y_hat.detach(), y)

    n = len(loader)
    return ce_sum / n, acc_sum / n


def main():
    args = parse_args()
    C = args.latent_channels
    sys_label = args.system

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snr = args.snr_db_fixed
    snr_label = "inf" if math.isinf(snr) else f"{snr:g}"
    # A clean-channel (or any non-10dB) run is a verification PROBE — it must NOT
    # overwrite the production 10dB head checkpoint that joint_vib.py loads.
    is_probe = math.isinf(snr) or snr != 10.0
    print(f"Device: {device}, System: {sys_label}, C={C}, SNR_fixed={snr_label}dB"
          f"{' (PROBE)' if is_probe else ''}")
    if sys_label == "A":
        print(f"ClassifierA architecture: {args.classifier_arch}")

    os.makedirs(args.save_dir, exist_ok=True)

    run_name = f"pretrain_head_{sys_label}_C{C}"
    if is_probe:
        run_name = f"probe_head_{sys_label}_C{C}_SNR{snr_label}"
    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=vars(args),
        tags=["head_probe" if is_probe else "head_warmup",
              f"System{sys_label}", f"C{C}", f"SNR{snr_label}"],
    )

    train_dl, val_dl, _ = get_cifar10_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    # Load frozen VAE
    vae_ckpt = args.vae_ckpt or os.path.join(args.save_dir, f"vae_C{C}_pretrained.pt")
    if not os.path.isfile(vae_ckpt):
        raise FileNotFoundError(
            f"VAE checkpoint not found: {vae_ckpt}\n"
            f"Run train/pretrain_vae.py --latent_channels {C} first."
        )
    vae = VAE(latent_channels=C).to(device)
    ckpt = torch.load(vae_ckpt, map_location=device, weights_only=True)
    vae.load_state_dict(ckpt["state_dict"])
    for p in vae.parameters():
        p.requires_grad_(False)
    print(f"Loaded frozen VAE from {vae_ckpt}")

    channel = AWGNChannel().to(device)  # non-trainable by design

    # Build classifier head
    if sys_label == "A":
        clf = ClassifierA(latent_channels=C, arch=args.classifier_arch).to(device)
        lr = 1e-3
    else:
        clf = build_classifier_B(pretrained=True).to(device)
        lr = 1e-4  # lower LR for pretrained ResNet

    n_params = sum(p.numel() for p in clf.parameters()) / 1e6
    print(f"Classifier params: {n_params:.1f}M")

    optimizer = optim.Adam(clf.parameters(), lr=lr)
    scheduler = lr_sched.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    # System A checkpoints are arch-tagged so the four architectures don't clobber
    # each other; joint_vib.py loads the matching name. System B is unchanged.
    arch_tag = f"{args.classifier_arch}_" if sys_label == "A" else ""
    if is_probe:
        ckpt_path = os.path.join(
            args.save_dir,
            f"classifier_{sys_label}_C{C}_{arch_tag}probe_SNR{snr_label}.pt")
    else:
        ckpt_path = os.path.join(
            args.save_dir,
            f"classifier_{sys_label}_C{C}_{arch_tag}pretrained.pt")

    for epoch in range(1, args.epochs + 1):
        train_ce, train_acc = run_epoch(
            sys_label, clf, vae, channel, train_dl, optimizer, device,
            snr_db=args.snr_db_fixed, train=True
        )
        val_ce, val_acc = run_epoch(
            sys_label, clf, vae, channel, val_dl, optimizer, device,
            snr_db=args.snr_db_fixed, train=False
        )
        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:2d}/{args.epochs} | "
            f"train CE={train_ce:.4f} acc={train_acc*100:.1f}% | "
            f"val CE={val_ce:.4f} acc={val_acc*100:.1f}% | lr={lr_now:.2e}"
        )
        wandb.log({
            "epoch": epoch,
            "train/ce": train_ce, "train/acc": train_acc,
            "val/ce": val_ce,     "val/acc": val_acc,
            "lr": lr_now,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "state_dict": clf.state_dict(),
                "config": {
                    "system": sys_label,
                    "latent_channels": C,
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "snr_db_fixed": args.snr_db_fixed,
                },
            }, ckpt_path)
            print(f"  -> Saved best head (val_acc={val_acc*100:.1f}%)")

    wandb.finish()
    print(f"Head warmup complete. Best val acc: {best_val_acc*100:.1f}%. Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
