"""Stage 3b + 3c: Joint VIB training.

Stage 3b: Load pretrained VAE + classifier heads, unfreeze and jointly fine-tune
          with VIB loss (CE + β·KL for System A; CE + λ·MSE + β·KL for System B).

Stage 3c (--no_pretrain): Random init VAE + classifier — the deep JSCC ablation.
          This produces the comparison data for Plot 6 (most important result figure).

Usage — Stage 3b (System A, β sweep):
    python train/joint_vib.py --system A --beta 0.01 --latent_channels 128
    python train/joint_vib.py --system A --beta 0.001 --latent_channels 128

Usage — Stage 3b (System B, λ sweep):
    python train/joint_vib.py --system B --beta 0.01 --lam 1.0 --latent_channels 128
    python train/joint_vib.py --system B --beta 0.01 --lam 0.0 --latent_channels 128

Usage — Stage 3c (ablation, C=128 only):
    python train/joint_vib.py --system A --beta 0.01 --no_pretrain --latent_channels 128
    python train/joint_vib.py --system B --beta 0.01 --lam 1.0 --no_pretrain --latent_channels 128
"""

import os
import sys
import csv
import math
import argparse
import numpy as np

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cifar10 import get_cifar10_loaders
from models.vae import VAE
from models.channel import AWGNChannel
from models.classifier import ClassifierA, build_classifier_B
from models.pipeline import SystemA, SystemB
from utils.losses import loss_system_A, loss_system_B
from utils.metrics import compute_accuracy, compute_psnr


def parse_args():
    p = argparse.ArgumentParser(description="Stage 3b/3c: Joint VIB training")
    p.add_argument("--system", type=str, required=True, choices=["A", "B"])
    p.add_argument("--latent_channels", type=int, default=128, choices=[4, 8, 16, 32, 64, 128])
    p.add_argument(
        "--classifier_arch",
        type=str,
        default="conv_se_gap",
        choices=["flatten_mlp", "conv_se_gap", "cbam_conv", "resblock_head", "gap_linear"],
        help=(
            "ClassifierA architecture (System A only). "
            "flatten_mlp: baseline flatten+MLP (matches prior implementation). "
            "conv_se_gap: 1x1 conv + squeeze-excite + GAP (lightweight, recommended). "
            "cbam_conv: 3x3 conv + CBAM channel+spatial attention + GAP. "
            "resblock_head: 2x ResNet blocks + GAP (strongest spatial processing)."
        ),
    )
    p.add_argument("--beta", type=float, default=0.01,
                   help="IB trade-off (0.0, 0.001, 0.01, 0.1, 1.0)")
    p.add_argument("--beta_warmup", type=float, default=None,
                   help="KL 'beta shock': hold this high beta for --beta_warmup_epochs to crush the "
                        "pretrained encoder's hoarded spatial info, then cosine-anneal to --beta. "
                        "None = off (constant --beta).")
    p.add_argument("--beta_warmup_epochs", type=int, default=0,
                   help="Epochs held at --beta_warmup before the cosine descent to --beta. 0 = off.")
    p.add_argument("--beta_anneal_epochs", type=int, default=None,
                   help="Length (epochs) of the cosine descent from --beta_warmup down to --beta, "
                        "starting after the warmup hold. After that the schedule HOLDS at --beta for "
                        "the rest of training. None = anneal all the way to the final epoch (legacy "
                        "behavior). Use a short value (e.g. 10) so a low target --beta dominates "
                        "training in a beta-sweep instead of being diluted by a slow descent.")
    p.add_argument("--lam", type=float, default=1.0,
                   help="System B: reconstruction weight. 0.0 = ablation (no MSE grad to decoder)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--no_pretrain", action="store_true",
                   help="Stage 3c: random init (no Phase 2 checkpoint). Run C=128 only.")
    p.add_argument("--no_head_warmup", action="store_true",
                   help="Skip loading the Stage-3a head warmup checkpoint — the "
                        "classifier starts from random init while the VAE is STILL "
                        "warm-started. Isolates the value of head warmup vs. VAE "
                        "pretraining alone. (Ignored if --no_pretrain is set.)")
    p.add_argument("--clf_no_pretrain", action="store_true",
                   help="System B only: build the ResNet-18 classifier from RANDOM "
                        "init (no ImageNet weights) while the VAE is STILL warm-started "
                        "from its pretrained checkpoint. Ablation: 'pretrained VAE + "
                        "untrained ResNet' vs. the default 'pretrained VAE + pretrained "
                        "ResNet'. (Ignored if --no_pretrain is set.)")
    p.add_argument("--vae_ckpt", type=str, default=None)
    p.add_argument("--head_ckpt", type=str, default=None)
    # --- classifier regularization (System A; defaults are all no-ops) ---
    p.add_argument("--weight_decay", type=float, default=0.0,
                   help="AdamW-style L2 weight decay applied to the CLASSIFIER param "
                        "group only (encoder unaffected). 0.0 = off.")
    p.add_argument("--label_smoothing", type=float, default=0.0,
                   help="Label smoothing for the System-A cross-entropy. 0.0 = off.")
    # --- differential learning rates (System A) ---
    p.add_argument("--lr_encoder", type=float, default=1e-5,
                   help="System-A encoder LR (slow: warm-started encoder morphs gently to "
                        "avoid catastrophic forgetting).")
    p.add_argument("--lr_head", type=float, default=1e-3,
                   help="System-A classifier-head LR (fast: random head learns quickly).")
    # --- train-only augmentation parity with the JFS recipe ---
    p.add_argument("--augment", action="store_true",
                   help="Train-ONLY data augmentation (RandomCrop+flip); val/test stay clean.")
    p.add_argument("--random_erasing", type=float, default=0.0,
                   help="RandomErasing/Cutout probability on train (needs --augment); 0.0 = off.")
    p.add_argument("--clf_dropout", type=float, default=None,
                   help="Override dropout in the flatten_mlp head (e.g. 0.5). "
                        "Ignored for other architectures.")
    p.add_argument("--clf_hidden", type=int, default=None,
                   help="Override hidden dim in the flatten_mlp head (e.g. 256). "
                        "Ignored for other architectures.")
    p.add_argument("--run_tag", type=str, default="",
                   help="Optional suffix appended to checkpoint / CSV / wandb run "
                        "names so regularization / aux-VAE variants don't overwrite "
                        "the baseline (e.g. 'reg', 'auxvae').")
    p.add_argument("--save_dir", type=str, default="./checkpoints")
    p.add_argument("--results_dir", type=str, default="./results")
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--wandb_project", type=str, default="IB-ToC")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_amp", action="store_true")
    return p.parse_args()


def build_run_name(args):
    if args.no_pretrain:
        tag = "nopretrain"
    elif getattr(args, "no_head_warmup", False):
        tag = "joint_nohead"   # VAE warm-started, head random
    else:
        tag = "joint"
    suffix = f"_{args.run_tag}" if getattr(args, "run_tag", "") else ""
    if args.system == "B":
        return f"{tag}_{args.system}_C{args.latent_channels}_beta{args.beta}_lam{args.lam}{suffix}"
    # System A: arch-tag so the four ClassifierA architectures get distinct
    # checkpoints / CSVs / wandb run names instead of overwriting each other.
    return f"{tag}_{args.system}_C{args.latent_channels}_beta{args.beta}_{args.classifier_arch}{suffix}"


def build_checkpoint_path(save_dir, args):
    name = build_run_name(args)
    return os.path.join(save_dir, f"{name}.pt")


def build_csv_path(results_dir, args):
    os.makedirs(os.path.join(results_dir, "logs"), exist_ok=True)
    name = build_run_name(args)
    return os.path.join(results_dir, "logs", f"{name}.csv")


def build_optimizer(pipeline, args):
    """Separate param groups with different LRs per component."""
    if args.system == "A":
        # Freeze decoder — not used in System A
        for p in pipeline.vae.decoder.parameters():
            p.requires_grad_(False)
        # Differential LRs: slow warm-started encoder, fast random head.
        # Weight decay applied to BOTH groups (AdamW), matching the JFS recipe.
        wd = getattr(args, "weight_decay", 0.0)
        param_groups = [
            {"params": pipeline.vae.encoder.parameters(), "lr": args.lr_encoder,
             "name": "encoder", "weight_decay": wd},
            {"params": pipeline.classifier.parameters(),  "lr": args.lr_head,
             "name": "classifier", "weight_decay": wd},
        ]
    else:
        # System B: three separate LRs (unchanged)
        param_groups = [
            {"params": pipeline.vae.encoder.parameters(), "lr": 1e-4,  "name": "encoder"},
            {"params": pipeline.vae.decoder.parameters(), "lr": 1e-4,  "name": "decoder"},
            {"params": pipeline.classifier.parameters(),  "lr": 1e-5,  "name": "classifier"},
        ]
    return optim.AdamW(param_groups)


def compute_beta(epoch, args):
    """Per-epoch beta for the 'beta shock' KL warm-up (1-indexed epoch).

    epochs 1..W           -> beta_warmup (high; crush the pretrained encoder's hoarded info)
    epochs W+1..epochs     -> cosine anneal beta_warmup -> beta
    Off (returns args.beta) when --beta_warmup is None or --beta_warmup_epochs <= 0.
    """
    W = args.beta_warmup_epochs
    if args.beta_warmup is None or W <= 0:
        return args.beta                      # schedule off -> constant beta
    if epoch <= W:
        return args.beta_warmup               # shock window: hold high beta
    anneal = getattr(args, "beta_anneal_epochs", None) or (args.epochs - W)
    progress = min(1.0, (epoch - W) / max(1, anneal))   # clamp -> hold target after anneal
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.beta + (args.beta_warmup - args.beta) * cos   # cosine over `anneal` epochs


def train_epoch(pipeline, loader, optimizer, scaler, args, device, use_amp, beta):
    pipeline.train()
    total_sum = ce_sum = kl_sum = mse_sum = acc_sum = snr_sum = 0.0

    for x, y in tqdm(loader, desc="  train", leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            if args.system == "A":
                y_hat, mu, logvar, snr = pipeline(x)
                total, ce, kl = loss_system_A(y_hat, y, mu, logvar, beta,
                                              label_smoothing=args.label_smoothing)
                mse = 0.0
            else:
                y_hat, x_hat, mu, logvar, snr = pipeline(x)
                total, ce, mse, kl = loss_system_B(y_hat, y, x_hat, x, mu, logvar,
                                                    beta, args.lam)

        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for g in optimizer.param_groups for p in g["params"]], 1.0
        )
        scaler.step(optimizer)
        scaler.update()

        total_sum += total.item()
        ce_sum    += ce
        kl_sum    += kl
        mse_sum   += mse if isinstance(mse, float) else mse
        acc_sum   += compute_accuracy(y_hat.detach(), y)
        snr_sum   += snr

    n = len(loader)
    return (total_sum/n, ce_sum/n, kl_sum/n, mse_sum/n, acc_sum/n, snr_sum/n)


@torch.no_grad()
def val_epoch(pipeline, loader, args, device, beta, snr_db_eval=float("inf")):
    """Validate at SNR=inf (clean channel) for apples-to-apples comparison with
    the JFS baseline (scratch_joint.py also validates at inf)."""
    pipeline.eval()
    total_sum = ce_sum = kl_sum = mse_sum = acc_sum = psnr_sum = 0.0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        if args.system == "A":
            y_hat, mu, logvar, _ = pipeline(x, snr_db=snr_db_eval)
            total, ce, kl = loss_system_A(y_hat, y, mu, logvar, beta)
            mse = 0.0
        else:
            y_hat, x_hat, mu, logvar, _ = pipeline(x, snr_db=snr_db_eval)
            total, ce, mse, kl = loss_system_B(y_hat, y, x_hat, x, mu, logvar,
                                                beta, args.lam)
            psnr_sum += compute_psnr(x_hat, x)

        total_sum += total.item()
        ce_sum    += ce
        kl_sum    += kl
        mse_sum   += mse if isinstance(mse, float) else mse
        acc_sum   += compute_accuracy(y_hat, y)

    n = len(loader)
    return (total_sum/n, ce_sum/n, kl_sum/n, mse_sum/n, acc_sum/n, psnr_sum/n)


def write_csv_header(csv_path, system):
    fieldnames = [
        "epoch", "train_loss", "train_ce", "train_kl", "train_mse", "train_acc", "train_mean_snr",
        "val_loss",  "val_ce",  "val_kl",  "val_mse",  "val_acc",   "val_psnr",
        "beta", "lam", "C", "system", "classifier_arch",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
    return fieldnames


def append_csv_row(csv_path, fieldnames, row):
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


def main():
    args = parse_args()
    C = args.latent_channels

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = not args.no_amp and device.type == "cuda"

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    run_name = build_run_name(args)
    print(f"Run: {run_name} | Device: {device} | AMP: {use_amp}")
    if args.system == "A":
        print(f"ClassifierA architecture: {args.classifier_arch}")
        if (args.weight_decay or args.label_smoothing
                or args.clf_dropout is not None or args.clf_hidden is not None):
            print(f"  Regularization: weight_decay={args.weight_decay} "
                  f"label_smoothing={args.label_smoothing} "
                  f"clf_dropout={args.clf_dropout} clf_hidden={args.clf_hidden}")

    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=vars(args),
        tags=[
            f"System{args.system}", f"C{C}",
            f"beta{args.beta}",
            "no_pretrain" if args.no_pretrain else "pretrained",
        ],
    )

    train_dl, val_dl, _ = get_cifar10_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        augment=args.augment,
        random_erasing=args.random_erasing,
    )

    # ── Build pipeline ──────────────────────────────────────────────────────
    vae = VAE(latent_channels=C).to(device)
    channel = AWGNChannel().to(device)

    if args.system == "A":
        # Forward regularization overrides only to the flatten_mlp head (the only
        # arch that accepts hidden_dim / dropout); other archs take no extra kwargs.
        arch_kwargs = {}
        if args.classifier_arch == "flatten_mlp":
            if args.clf_hidden is not None:
                arch_kwargs["hidden_dim"] = args.clf_hidden
            if args.clf_dropout is not None:
                arch_kwargs["dropout"] = args.clf_dropout
        clf = ClassifierA(latent_channels=C, arch=args.classifier_arch,
                          **arch_kwargs).to(device)
        pipeline = SystemA(vae, channel, clf)
    else:
        # ImageNet weights unless this is the Stage-3c full-random ablation
        # (--no_pretrain) or the classifier-only random ablation (--clf_no_pretrain,
        # which keeps the VAE warm-started).
        clf_pretrained = (not args.no_pretrain) and (not args.clf_no_pretrain)
        clf = build_classifier_B(pretrained=clf_pretrained).to(device)
        if args.clf_no_pretrain and not args.no_pretrain:
            print("System B: ResNet-18 classifier from RANDOM init (VAE still warm-started).")
        pipeline = SystemB(vae, channel, clf)

    pipeline = pipeline.to(device)

    # ── Load checkpoints (Stage 3b) or leave random (Stage 3c) ─────────────
    if not args.no_pretrain:
        vae_ckpt = args.vae_ckpt or os.path.join(args.save_dir, f"vae_C{C}_pretrained.pt")
        if not os.path.isfile(vae_ckpt):
            raise FileNotFoundError(
                f"VAE checkpoint not found: {vae_ckpt}\n"
                f"Run train/pretrain_vae.py --latent_channels {C} first."
            )
        vae_state = torch.load(vae_ckpt, map_location=device, weights_only=True)
        pipeline.vae.load_state_dict(vae_state["state_dict"])
        print(f"Loaded VAE from {vae_ckpt}")

        if args.no_head_warmup or args.clf_no_pretrain:
            print("Skipping Stage-3a head warmup: classifier starts from random init "
                  "(VAE is still warm-started).")
        else:
            # System A heads are arch-tagged (pretrain_heads.py writes the matching name);
            # System B has a single ResNet-18 head.
            if args.system == "A":
                default_head = f"classifier_A_C{C}_{args.classifier_arch}_pretrained.pt"
            else:
                default_head = f"classifier_B_C{C}_pretrained.pt"
            head_ckpt = args.head_ckpt or os.path.join(args.save_dir, default_head)
            if os.path.isfile(head_ckpt):
                head_state = torch.load(head_ckpt, map_location=device, weights_only=True)
                pipeline.classifier.load_state_dict(head_state["state_dict"])
                print(f"Loaded classifier head from {head_ckpt}")
            else:
                print(f"[WARNING] Head checkpoint not found: {head_ckpt} — using random init for head.")
    else:
        print("Stage 3c: random init (no pretrained checkpoints loaded)")

    # ── Optimizer & scheduler ────────────────────────────────────────────────
    optimizer = build_optimizer(pipeline, args)
    scheduler = lr_sched.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(enabled=use_amp)

    total_params = sum(p.numel() for p in pipeline.parameters() if p.requires_grad) / 1e6
    print(f"Trainable params: {total_params:.1f}M")
    for g in optimizer.param_groups:
        n = sum(p.numel() for p in g["params"]) / 1e6
        print(f"  {g['name']:12s}: {n:.1f}M params, lr={g['lr']:.1e}")

    # ── CSV setup ─────────────────────────────────────────────────────────────
    csv_path = build_csv_path(args.results_dir, args)
    fieldnames = write_csv_header(csv_path, args.system)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_acc = 0.0
    ckpt_path = build_checkpoint_path(args.save_dir, args)

    for epoch in range(1, args.epochs + 1):
        cur_beta = compute_beta(epoch, args)
        tr_total, tr_ce, tr_kl, tr_mse, tr_acc, tr_snr = train_epoch(
            pipeline, train_dl, optimizer, scaler, args, device, use_amp, cur_beta
        )
        va_total, va_ce, va_kl, va_mse, va_acc, va_psnr = val_epoch(
            pipeline, val_dl, args, device, args.beta
        )
        scheduler.step()

        lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}
        bpp_dim = C * 4 * 4 / (64 * 64)

        print(
            f"Epoch {epoch:2d}/{args.epochs} | "
            f"loss={tr_total:.4f} ce={tr_ce:.4f} kl={tr_kl:.4f} "
            + (f"mse={tr_mse:.4f} " if args.system == "B" else "")
            + f"acc={tr_acc*100:.1f}% | "
            f"val_acc={va_acc*100:.1f}% "
            + (f"psnr={va_psnr:.1f}dB " if args.system == "B" else "")
            + f"| snr~{tr_snr:.1f}dB beta={cur_beta:.4f}"
        )

        log = {
            "epoch": epoch,
            "train/loss": tr_total, "train/ce": tr_ce, "train/kl": tr_kl,
            "train/mse": tr_mse,    "train/acc": tr_acc, "train/mean_snr": tr_snr,
            "train/beta": cur_beta,
            "val/loss": va_total,   "val/ce": va_ce,    "val/kl": va_kl,
            "val/mse": va_mse,      "val/acc": va_acc,  "val/psnr": va_psnr,
            "bpp_dim": bpp_dim,
        }
        log.update({f"lr/{k}": v for k, v in lrs.items()})
        wandb.log(log)

        append_csv_row(csv_path, fieldnames, {
            "epoch": epoch,
            "train_loss": tr_total, "train_ce": tr_ce, "train_kl": tr_kl,
            "train_mse": tr_mse,    "train_acc": tr_acc, "train_mean_snr": tr_snr,
            "val_loss": va_total,   "val_ce": va_ce,    "val_kl": va_kl,
            "val_mse": va_mse,      "val_acc": va_acc,  "val_psnr": va_psnr,
            "beta": cur_beta, "lam": args.lam, "C": C, "system": args.system,
            "classifier_arch": args.classifier_arch,
        })

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({
                "state_dict": pipeline.state_dict(),
                "config": {
                    "system": args.system,
                    "latent_channels": C,
                    "classifier_arch": args.classifier_arch,
                    "beta": args.beta,
                    "beta_warmup": args.beta_warmup,
                    "beta_warmup_epochs": args.beta_warmup_epochs,
                    "beta_anneal_epochs": args.beta_anneal_epochs,
                    "lam": args.lam,
                    "no_pretrain": args.no_pretrain,
                    "no_head_warmup": args.no_head_warmup,
                    "clf_no_pretrain": args.clf_no_pretrain,
                    "weight_decay": args.weight_decay,
                    "label_smoothing": args.label_smoothing,
                    "lr_encoder": args.lr_encoder,
                    "lr_head": args.lr_head,
                    "augment": args.augment,
                    "random_erasing": args.random_erasing,
                    "clf_dropout": args.clf_dropout,
                    "clf_hidden": args.clf_hidden,
                    "run_tag": args.run_tag,
                    "vae_ckpt": args.vae_ckpt,
                    "epoch": epoch,
                    "val_acc": va_acc,
                    "val_psnr": va_psnr,
                    "bpp_dim": bpp_dim,
                },
            }, ckpt_path)
            print(f"  -> Saved best checkpoint (val_acc={va_acc*100:.1f}%)")

    wandb.finish()
    print(f"Joint VIB training complete. Best val acc: {best_val_acc*100:.1f}%. "
          f"Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
