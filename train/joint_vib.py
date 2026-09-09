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
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched
import torch.optim.swa_utils as swa_utils
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.registry import get_loaders, dataset_slug, DATASETS, DATASET_META, bpp_dim as registry_bpp_dim
from models.vae import VAE
from models.channel import AWGNChannel
from models.classifier import ClassifierA, build_classifier_B
from models.pipeline import SystemA, SystemB
from utils.losses import loss_system_A, loss_system_B
from utils.metrics import compute_accuracy, compute_psnr


def parse_args():
    p = argparse.ArgumentParser(description="Stage 3b/3c: Joint VIB training")
    p.add_argument("--dataset", type=str, default="cifar10", choices=DATASETS,
                   help="cifar10 (64x64, 4x4 latent) or imagenette (128x128, "
                        "8x8 latent). Non-cifar10 runs get a dataset slug in "
                        "run/checkpoint/CSV names, and the default --vae_ckpt / "
                        "--kd_teacher paths resolve to dataset-slugged files.")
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
    # --- Tier-1 experiments (System A; defaults are all no-ops) ---------------
    p.add_argument("--snr_db_min", type=float, default=-10.0,
                   help="E1: lower bound of the per-batch training SNR range (dB). "
                        "-20 extends noise-aware training into the deep-negative regime.")
    p.add_argument("--snr_db_max", type=float, default=20.0,
                   help="E1: upper bound of the per-batch training SNR range (dB).")
    p.add_argument("--kd_lambda", type=float, default=0.0,
                   help="E2: knowledge-distillation weight. KD term = T^2 * "
                        "KL(softmax(teacher(x)/T) || softmax(y_hat/T)) added to the VIB "
                        "loss; teacher sees the CLEAN image. 0.0 = off.")
    p.add_argument("--kd_snr_gate_db", type=float, default=None,
                   help="E7: zero the KD term for batches whose sampled SNR (dB) is "
                        "below this gate. Removes the clean-teacher tax in the deep-"
                        "negative regime so KD + extended-SNR floors compose. "
                        "None = off (KD applied at every SNR).")
    p.add_argument("--swa", action="store_true",
                   help="E6: stochastic weight averaging over the last "
                        "(1-swa_start_frac) of epochs, plus a BN-recalibration "
                        "pass. The SWA weights replace the saved checkpoint only "
                        "if they beat the best per-epoch val accuracy.")
    p.add_argument("--swa_start_frac", type=float, default=0.75,
                   help="Fraction of --epochs after which SWA snapshots start.")
    p.add_argument("--sam_rho", type=float, default=0.0,
                   help="Sharpness-aware minimization neighborhood size. 0 = off. "
                        "Doubles the per-step cost and forces AMP off.")
    p.add_argument("--kd_T", type=float, default=4.0,
                   help="E2: distillation temperature.")
    p.add_argument("--freeze_decoder", action="store_true",
                   help="System B: keep the decoder at its pretrained weights "
                        "(excluded from the optimizer). Prevents the §20b "
                        "collapse where CE gradients through the decoder "
                        "replace reconstruction with a private code.")
    p.add_argument("--mixup_alpha", type=float, default=0.0,
                   help="Mixup Beta(alpha, alpha) on inputs (System A only; "
                        "0 = off). CE mixes convexly over the two label sets; "
                        "the KD teacher sees the mixed image, so soft targets "
                        "stay consistent. Incompatible with --latent_mask_p / "
                        "--nc_lambda.")
    p.add_argument("--randaugment", action="store_true",
                   help="Enable RandAugment in the train transform (loaders "
                        "that support it; currently resisc45). Only active "
                        "together with --augment.")
    p.add_argument("--kd_teacher", type=str, default=None,
                   help="E2: frozen clean-image teacher checkpoint (ResNet-18 upper "
                        "bound). Default: resnet18_cifar10_cifar10_baseline.pt for "
                        "cifar10, resnet18_{dataset}_teacher.pt otherwise.")
    p.add_argument("--nc_lambda", type=float, default=0.0,
                   help="E3: noise-consistency weight. Adds KL(p(y|z_clean) || p(y|z_noisy)) "
                        "with the clean-latent posterior as (detached) target — Monte-Carlo "
                        "form of the Fisher-information channel-noise regularizer "
                        "(arXiv:2503.12907). 0.0 = off.")
    p.add_argument("--latent_mask_p", type=float, default=0.0,
                   help="E4: train-only latent-channel masking probability. Each latent "
                        "channel is independently zeroed with prob p BEFORE power "
                        "normalization (at least one channel always kept). 0.0 = off.")
    # --- pause / resume for overnight queues ----------------------------------
    p.add_argument("--stop_file", type=str, default="./results/PAUSE",
                   help="If this file exists at an epoch boundary, save a full resume "
                        "checkpoint (<ckpt>_resume.pt) and exit with code 3.")
    p.add_argument("--resume", action="store_true",
                   help="Resume from <ckpt>_resume.pt if it exists (model, optimizer, "
                        "scheduler, scaler, epoch, best_val_acc); no-op otherwise.")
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
    # Dataset slug: empty for cifar10 (all legacy names unchanged), else
    # "{dataset}_" so runs on different datasets can never collide.
    ds = dataset_slug(getattr(args, "dataset", "cifar10"))
    if args.system == "B":
        return f"{tag}_{args.system}_{ds}C{args.latent_channels}_beta{args.beta}_lam{args.lam}{suffix}"
    # System A: arch-tag so the four ClassifierA architectures get distinct
    # checkpoints / CSVs / wandb run names instead of overwriting each other.
    return f"{tag}_{args.system}_{ds}C{args.latent_channels}_beta{args.beta}_{args.classifier_arch}{suffix}"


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
        # System B: three separate LRs. --freeze_decoder pins the decoder at
        # its pretrained weights so the CE gradient cannot repurpose it into a
        # private code (the §20b RadioML collapse) — reconstruct-then-classify
        # semantics hold by construction.
        if getattr(args, "freeze_decoder", False):
            for p in pipeline.vae.decoder.parameters():
                p.requires_grad_(False)
        # 1e-5 is calibrated for the ImageNet-pretrained ResNet; a
        # from-scratch iq classifier needs the fast-head LR.
        clf_lr = (args.lr_head
                  if DATASET_META[args.dataset].get("kind", "image") == "iq"
                  else 1e-5)
        param_groups = [
            {"params": pipeline.vae.encoder.parameters(), "lr": 1e-4,  "name": "encoder"},
            {"params": pipeline.classifier.parameters(),  "lr": clf_lr, "name": "classifier"},
        ]
        if not getattr(args, "freeze_decoder", False):
            param_groups.insert(1, {"params": pipeline.vae.decoder.parameters(),
                                    "lr": 1e-4, "name": "decoder"})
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


def forward_A_extended(pipeline, x, mask_p=0.0, need_clean=False):
    """System-A forward with the Tier-1 hooks.

    Replicates SystemA.forward (encode -> reparameterize -> channel -> head) but
    optionally (a) masks whole latent channels before power normalization (E4)
    and (b) runs a second, clean-channel pass of the SAME z through the head so
    a noise-consistency loss can compare the two posteriors (E3). The channel
    layer re-normalizes power on every call, so masking never violates the
    average power constraint.
    """
    mu, logvar = pipeline.vae.encode(x)
    z = pipeline.vae.reparameterize(mu, logvar)
    if mask_p > 0.0:
        mask_shape = (z.size(0), z.size(1)) + (1,) * (z.dim() - 2)
        keep = (torch.rand(mask_shape, device=z.device) >= mask_p).float()
        all_masked = keep.sum(dim=1, keepdim=True).eq(0)  # guarantee >=1 channel kept
        keep = torch.where(all_masked, torch.ones_like(keep), keep)
        z = z * keep
    z_noisy, snr = pipeline.channel(z)
    y_hat = pipeline.classifier(z_noisy)
    y_clean = None
    if need_clean:
        z_clean, _ = pipeline.channel(z, snr_db=float("inf"))
        y_clean = pipeline.classifier(z_clean)
    return y_hat, y_clean, mu, logvar, snr


def train_epoch(pipeline, loader, optimizer, scaler, args, device, use_amp, beta,
                teacher=None):
    pipeline.train()
    total_sum = ce_sum = kl_sum = mse_sum = acc_sum = snr_sum = 0.0
    kd_sum = nc_sum = 0.0
    use_ext = args.system == "A" and (args.latent_mask_p > 0.0 or args.nc_lambda > 0.0)

    use_sam = getattr(args, "sam_rho", 0.0) > 0.0

    for x, y in tqdm(loader, desc="  train", leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        # Mixup: mix inputs ONCE per batch (so both SAM passes see the same
        # mix); CE mixes convexly inside compute_losses. Teacher KD targets
        # are computed on the mixed image.
        mix_lam, y_perm = None, None
        if args.system == "A" and getattr(args, "mixup_alpha", 0.0) > 0.0:
            mix_lam = float(torch.distributions.Beta(
                args.mixup_alpha, args.mixup_alpha).sample())
            perm = torch.randperm(x.size(0), device=x.device)
            y_perm = y[perm]
            x = mix_lam * x + (1.0 - mix_lam) * x[perm]

        def compute_losses():
            """One full forward + loss composition (fresh channel noise per call)."""
            with autocast(enabled=use_amp):
                if args.system == "A":
                    if use_ext:
                        y_hat, y_clean, mu, logvar, snr = forward_A_extended(
                            pipeline, x, mask_p=args.latent_mask_p,
                            need_clean=args.nc_lambda > 0.0)
                    else:
                        y_hat, mu, logvar, snr = pipeline(x)
                        y_clean = None
                    total, ce, kl = loss_system_A(y_hat, y, mu, logvar, beta,
                                                  label_smoothing=args.label_smoothing)
                    if mix_lam is not None:
                        # Convex CE mix; the KL term is identical in both, so
                        # the combination leaves beta*KL exactly unchanged.
                        total_b, ce_b, _ = loss_system_A(
                            y_hat, y_perm, mu, logvar, beta,
                            label_smoothing=args.label_smoothing)
                        total = mix_lam * total + (1.0 - mix_lam) * total_b
                        ce = mix_lam * ce + (1.0 - mix_lam) * ce_b
                    mse = 0.0
                    kd_val = nc_val = 0.0
                    # E2: distill from the frozen clean-image teacher.
                    # E7 (--kd_snr_gate_db): skip batches sampled below the gate —
                    # the clean-teacher target conflicts with a noise-destroyed latent.
                    gate = getattr(args, "kd_snr_gate_db", None)
                    if (teacher is not None and args.kd_lambda > 0.0
                            and (gate is None or snr >= gate)):
                        with torch.no_grad():
                            t_logits = teacher(x)
                        T = args.kd_T
                        kd = F.kl_div(F.log_softmax(y_hat / T, dim=1),
                                      F.softmax(t_logits / T, dim=1),
                                      reduction="batchmean") * (T * T)
                        total = total + args.kd_lambda * kd
                        kd_val = kd.item()
                    # E3: pull the noisy-latent posterior toward the clean-latent one
                    if y_clean is not None and args.nc_lambda > 0.0:
                        nc = F.kl_div(F.log_softmax(y_hat, dim=1),
                                      F.softmax(y_clean.detach(), dim=1),
                                      reduction="batchmean")
                        total = total + args.nc_lambda * nc
                        nc_val = nc.item()
                else:
                    y_hat, x_hat, mu, logvar, snr = pipeline(x)
                    total, ce, mse, kl = loss_system_B(y_hat, y, x_hat, x, mu, logvar,
                                                        beta, args.lam)
                    kd_val = nc_val = 0.0
                    # KD for System B (added 2026-09-08; before this the flag
                    # was silently ignored in the B branch — see §20b). Same
                    # form as E2: teacher sees the clean input, the student's
                    # logits come from the reconstruction.
                    gate = getattr(args, "kd_snr_gate_db", None)
                    if (teacher is not None and args.kd_lambda > 0.0
                            and (gate is None or snr >= gate)):
                        with torch.no_grad():
                            t_logits = teacher(x)
                        T = args.kd_T
                        kd = F.kl_div(F.log_softmax(y_hat / T, dim=1),
                                      F.softmax(t_logits / T, dim=1),
                                      reduction="batchmean") * (T * T)
                        total = total + args.kd_lambda * kd
                        kd_val = kd.item()
            return total, ce, kl, mse, y_hat, snr, kd_val, nc_val

        total, ce, kl, mse, y_hat, snr, kd_val, nc_val = compute_losses()
        clip_params = [p for g in optimizer.param_groups for p in g["params"]]

        if use_sam:
            # SAM (arXiv:2010.01412): step to the worst-case neighbor w + e(w),
            # take the gradient there, then update from w. AMP is forced off in
            # this path (see main), so plain backward/step is safe.
            total.backward()
            with torch.no_grad():
                grad_norm = torch.norm(torch.stack(
                    [p.grad.norm(2) for p in clip_params if p.grad is not None]), 2)
                scale = args.sam_rho / (grad_norm + 1e-12)
                perturbs = []
                for p_ in clip_params:
                    if p_.grad is None:
                        continue
                    e_w = p_.grad * scale
                    p_.add_(e_w)
                    perturbs.append((p_, e_w))
            optimizer.zero_grad(set_to_none=True)
            total_perturbed = compute_losses()[0]
            total_perturbed.backward()
            with torch.no_grad():
                for p_, e_w in perturbs:
                    p_.sub_(e_w)
            torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
            optimizer.step()
        else:
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
            scaler.step(optimizer)
            scaler.update()

        total_sum += total.item()
        ce_sum    += ce
        kl_sum    += kl
        mse_sum   += mse if isinstance(mse, float) else mse
        acc_sum   += compute_accuracy(y_hat.detach(), y)
        snr_sum   += snr
        kd_sum    += kd_val
        nc_sum    += nc_val

    n = len(loader)
    return (total_sum/n, ce_sum/n, kl_sum/n, mse_sum/n, acc_sum/n, snr_sum/n,
            kd_sum/n, nc_sum/n)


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


CSV_FIELDNAMES = [
    "epoch", "train_loss", "train_ce", "train_kl", "train_mse", "train_acc", "train_mean_snr",
    "train_kd", "train_nc",
    "val_loss",  "val_ce",  "val_kl",  "val_mse",  "val_acc",   "val_psnr",
    "beta", "lam", "C", "system", "classifier_arch",
]


def write_csv_header(csv_path, system):
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
    return CSV_FIELDNAMES


def append_csv_row(csv_path, fieldnames, row):
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


def build_ckpt_config(args, C, epoch, val_acc, val_psnr, bpp_dim):
    """Full config metadata stored inside every saved checkpoint."""
    return {
        "dataset": getattr(args, "dataset", "cifar10"),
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
        "snr_db_min": args.snr_db_min,
        "snr_db_max": args.snr_db_max,
        "kd_lambda": args.kd_lambda,
        "kd_T": args.kd_T,
        "mixup_alpha": args.mixup_alpha,
        "randaugment": args.randaugment,
        "freeze_decoder": args.freeze_decoder,
        "kd_snr_gate_db": args.kd_snr_gate_db,
        "swa": args.swa,
        "swa_start_frac": args.swa_start_frac if args.swa else None,
        "sam_rho": args.sam_rho,
        "nc_lambda": args.nc_lambda,
        "latent_mask_p": args.latent_mask_p,
        "epoch": epoch,
        "val_acc": val_acc,
        "val_psnr": val_psnr,
        "bpp_dim": bpp_dim,
    }


def main():
    args = parse_args()
    C = args.latent_channels

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = not args.no_amp and device.type == "cuda"
    if args.sam_rho > 0.0 and use_amp:
        use_amp = False
        print(f"SAM enabled (rho={args.sam_rho}) — AMP forced OFF (two-pass "
              f"updates, ~2x step cost).")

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

    if args.mixup_alpha > 0.0 and (args.latent_mask_p > 0.0 or args.nc_lambda > 0.0):
        raise ValueError("--mixup_alpha is incompatible with --latent_mask_p / "
                         "--nc_lambda (extended forward path).")

    loader_kwargs = dict(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        augment=args.augment,
        random_erasing=args.random_erasing,
    )
    if args.randaugment:
        # opt-in kwarg: only loaders that support it accept this
        loader_kwargs["randaugment"] = True
    train_dl, val_dl, _ = get_loaders(args.dataset, **loader_kwargs)

    # ── Build pipeline ──────────────────────────────────────────────────────
    if DATASET_META[args.dataset].get("kind", "image") == "iq":
        from models.vae1d import VAE1d
        vae = VAE1d(latent_channels=C).to(device)
    else:
        vae = VAE(latent_channels=C).to(device)
    channel = AWGNChannel(snr_db_min=args.snr_db_min,
                          snr_db_max=args.snr_db_max).to(device)
    if args.snr_db_min != -10.0 or args.snr_db_max != 20.0:
        print(f"Training SNR range: U({args.snr_db_min}, {args.snr_db_max}) dB")

    if args.system == "A":
        # Forward regularization overrides only to the flatten_mlp head (the only
        # arch that accepts hidden_dim / dropout); other archs take no extra kwargs.
        arch_kwargs = {}
        if args.classifier_arch == "flatten_mlp":
            if args.clf_hidden is not None:
                arch_kwargs["hidden_dim"] = args.clf_hidden
            if args.clf_dropout is not None:
                arch_kwargs["dropout"] = args.clf_dropout
        clf = ClassifierA(latent_channels=C,
                          num_classes=DATASET_META[args.dataset]["num_classes"],
                          arch=args.classifier_arch, **arch_kwargs).to(device)
        pipeline = SystemA(vae, channel, clf)
    else:
        # ImageNet weights unless this is the Stage-3c full-random ablation
        # (--no_pretrain) or the classifier-only random ablation (--clf_no_pretrain,
        # which keeps the VAE warm-started).
        clf_pretrained = (not args.no_pretrain) and (not args.clf_no_pretrain)
        if DATASET_META[args.dataset].get("kind", "image") == "iq":
            # reconstruct-then-classify on IQ: the classifier is the 1-D
            # IQResNet from scratch (no ImageNet analogue; pretrain flags moot)
            from models.iq_teacher import build_iq_teacher
            clf = build_iq_teacher(
                num_classes=DATASET_META[args.dataset]["num_classes"]).to(device)
        else:
            clf = build_classifier_B(
                num_classes=DATASET_META[args.dataset]["num_classes"],
                pretrained=clf_pretrained).to(device)
        if args.clf_no_pretrain and not args.no_pretrain:
            print("System B: ResNet-18 classifier from RANDOM init (VAE still warm-started).")
        pipeline = SystemB(vae, channel, clf)

    pipeline = pipeline.to(device)

    # ── Load checkpoints (Stage 3b) or leave random (Stage 3c) ─────────────
    if not args.no_pretrain:
        vae_ckpt = args.vae_ckpt or os.path.join(
            args.save_dir, f"vae_{dataset_slug(args.dataset)}C{C}_pretrained.pt")
        if not os.path.isfile(vae_ckpt):
            raise FileNotFoundError(
                f"VAE checkpoint not found: {vae_ckpt}\n"
                f"Run train/pretrain_vae.py --dataset {args.dataset} "
                f"--latent_channels {C} first."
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

    # ── KD teacher (E2) — kept OUTSIDE the pipeline so it never enters the
    #    saved state_dict and the checkpoint stays snr_sweep-compatible ───────
    teacher = None
    if args.system == "A" and args.kd_lambda > 0.0:
        if args.kd_teacher is None:
            args.kd_teacher = (
                "./checkpoints/resnet18_cifar10_cifar10_baseline.pt"
                if args.dataset == "cifar10"
                else f"./checkpoints/resnet18_{args.dataset}_teacher.pt")
        if not os.path.isfile(args.kd_teacher):
            raise FileNotFoundError(f"KD teacher checkpoint not found: {args.kd_teacher}")
        if DATASET_META[args.dataset].get("kind", "image") == "iq":
            from models.iq_teacher import build_iq_teacher
            teacher = build_iq_teacher(
                num_classes=DATASET_META[args.dataset]["num_classes"]).to(device)
        else:
            teacher = build_classifier_B(
                num_classes=DATASET_META[args.dataset]["num_classes"],
                pretrained=False).to(device)
        t_state = torch.load(args.kd_teacher, map_location=device, weights_only=True)
        teacher.load_state_dict(t_state["state_dict"])
        teacher.eval()
        for tp in teacher.parameters():
            tp.requires_grad_(False)
        print(f"KD teacher: {args.kd_teacher} "
              f"(val_acc={t_state.get('val_acc', float('nan'))*100:.1f}%, "
              f"lambda={args.kd_lambda}, T={args.kd_T})")

    # ── Optimizer & scheduler ────────────────────────────────────────────────
    optimizer = build_optimizer(pipeline, args)
    scheduler = lr_sched.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(enabled=use_amp)

    # ── SWA (E6): average weights over the tail of training ─────────────────
    swa_model = None
    swa_start_epoch = None
    if args.swa:
        swa_start_epoch = max(1, int(math.ceil(args.epochs * args.swa_start_frac)))
        swa_model = swa_utils.AveragedModel(pipeline)
        print(f"SWA enabled: averaging epochs {swa_start_epoch}..{args.epochs} "
              f"(start_frac={args.swa_start_frac}), BN recalibration at the end.")

    total_params = sum(p.numel() for p in pipeline.parameters() if p.requires_grad) / 1e6
    print(f"Trainable params: {total_params:.1f}M")
    for g in optimizer.param_groups:
        n = sum(p.numel() for p in g["params"]) / 1e6
        print(f"  {g['name']:12s}: {n:.1f}M params, lr={g['lr']:.1e}")

    # ── Resume from a paused run (full training state) ───────────────────────
    ckpt_path = build_checkpoint_path(args.save_dir, args)
    resume_path = ckpt_path.replace(".pt", "_resume.pt")
    best_val_acc = 0.0
    start_epoch = 1
    if args.resume and os.path.isfile(resume_path):
        # Our own file; holds optimizer/scheduler state, so weights_only=False.
        state = torch.load(resume_path, map_location=device, weights_only=False)
        pipeline.load_state_dict(state["pipeline"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if swa_model is not None and state.get("swa_model") is not None:
            swa_model.load_state_dict(state["swa_model"])
        best_val_acc = state["best_val_acc"]
        start_epoch = state["epoch"] + 1
        print(f"[resume] Continuing from epoch {start_epoch}/{args.epochs} "
              f"(best_val_acc so far: {best_val_acc*100:.1f}%)")

    # ── CSV setup (append when resuming mid-run) ─────────────────────────────
    csv_path = build_csv_path(args.results_dir, args)
    if start_epoch > 1 and os.path.isfile(csv_path):
        fieldnames = CSV_FIELDNAMES
    else:
        fieldnames = write_csv_header(csv_path, args.system)

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs + 1):
        cur_beta = compute_beta(epoch, args)
        tr_total, tr_ce, tr_kl, tr_mse, tr_acc, tr_snr, tr_kd, tr_nc = train_epoch(
            pipeline, train_dl, optimizer, scaler, args, device, use_amp, cur_beta,
            teacher=teacher
        )
        va_total, va_ce, va_kl, va_mse, va_acc, va_psnr = val_epoch(
            pipeline, val_dl, args, device, args.beta
        )
        scheduler.step()
        if swa_model is not None and epoch >= swa_start_epoch:
            swa_model.update_parameters(pipeline)

        lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}
        bpp_dim = registry_bpp_dim(args.dataset, C)

        print(
            f"Epoch {epoch:2d}/{args.epochs} | "
            f"loss={tr_total:.4f} ce={tr_ce:.4f} kl={tr_kl:.4f} "
            + (f"mse={tr_mse:.4f} " if args.system == "B" else "")
            + (f"kd={tr_kd:.4f} " if args.kd_lambda > 0.0 else "")
            + (f"nc={tr_nc:.4f} " if args.nc_lambda > 0.0 else "")
            + f"acc={tr_acc*100:.1f}% | "
            f"val_acc={va_acc*100:.1f}% "
            + (f"psnr={va_psnr:.1f}dB " if args.system == "B" else "")
            + f"| snr~{tr_snr:.1f}dB beta={cur_beta:.4f}",
            flush=True,
        )

        log = {
            "epoch": epoch,
            "train/loss": tr_total, "train/ce": tr_ce, "train/kl": tr_kl,
            "train/mse": tr_mse,    "train/acc": tr_acc, "train/mean_snr": tr_snr,
            "train/kd": tr_kd,      "train/nc": tr_nc,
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
            "train_kd": tr_kd,      "train_nc": tr_nc,
            "val_loss": va_total,   "val_ce": va_ce,    "val_kl": va_kl,
            "val_mse": va_mse,      "val_acc": va_acc,  "val_psnr": va_psnr,
            "beta": cur_beta, "lam": args.lam, "C": C, "system": args.system,
            "classifier_arch": args.classifier_arch,
        })

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({
                "state_dict": pipeline.state_dict(),
                "config": build_ckpt_config(args, C, epoch, va_acc, va_psnr, bpp_dim),
            }, ckpt_path)
            print(f"  -> Saved best checkpoint (val_acc={va_acc*100:.1f}%)")

        # ── Pause hook: graceful stop at the epoch boundary ──────────────────
        if args.stop_file and os.path.isfile(args.stop_file) and epoch < args.epochs:
            torch.save({
                "pipeline": pipeline.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "swa_model": swa_model.state_dict() if swa_model is not None else None,
                "best_val_acc": best_val_acc,
                "epoch": epoch,
            }, resume_path)
            print(f"[PAUSED] Stop file {args.stop_file} detected after epoch "
                  f"{epoch}/{args.epochs}. Resume state saved to {resume_path}.\n"
                  f"[PAUSED] Re-run the same command with --resume to continue.",
                  flush=True)
            wandb.finish()
            sys.exit(3)

    # ── SWA finalization: BN recalibration + val eval + conditional save ─────
    if swa_model is not None:
        print("SWA: recalibrating BN statistics over the train loader...")
        # update_bn runs the averaged pipeline in train mode, so the channel
        # samples SNR per batch exactly as during training — the BN stats are
        # recalibrated under the training noise distribution.
        swa_utils.update_bn(train_dl, swa_model, device=device)
        swa_pipeline = swa_model.module
        _, _, _, _, swa_acc, swa_psnr = val_epoch(
            swa_pipeline, val_dl, args, device, args.beta)
        print(f"SWA val_acc={swa_acc*100:.2f}% vs best per-epoch {best_val_acc*100:.2f}%")
        wandb.log({"val/swa_acc": swa_acc})
        if swa_acc > best_val_acc:
            bpp_dim = registry_bpp_dim(args.dataset, C)
            torch.save({
                "state_dict": swa_pipeline.state_dict(),
                "config": build_ckpt_config(args, C, args.epochs, swa_acc,
                                            swa_psnr, bpp_dim),
            }, ckpt_path)
            best_val_acc = swa_acc
            print(f"  -> SWA weights beat the best epoch — checkpoint replaced "
                  f"(val_acc={swa_acc*100:.2f}%)")
        else:
            print("  -> SWA below best per-epoch checkpoint; keeping the epoch weights.")

    if os.path.isfile(resume_path):
        os.remove(resume_path)   # run finished — drop the stale resume state

    wandb.finish()
    print(f"Joint VIB training complete. Best val acc: {best_val_acc*100:.1f}%. "
          f"Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
