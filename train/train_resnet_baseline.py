"""Clean-image ResNet-18 CIFAR-10 upper-bound baseline (Part B).

Trains an ImageNet-pretrained ResNet-18 directly on the raw (64x64-upsampled) CIFAR-10
images — NO VAE, NO channel, NO bottleneck, NO KL. This is the topline reference for the
paper: the best classification accuracy with full image access, measured through the
SAME image domain (64x64) and the SAME seeded 40k/10k/10k split as the System-A
bottleneck results, so it is directly comparable to the ~88% compressed-classifier
plateau.

Reuses:
    data.cifar10.get_cifar10_loaders   (64x64, augment/cutout, clean val/test)
    models.classifier.build_classifier_B  (torchvision resnet18, IMAGENET1K_V1, FC->10)
    utils.metrics.compute_accuracy

Usage:
    python train/train_resnet_baseline.py --epochs 50 --augment --random_erasing 0.25
"""

import os
import sys
import csv
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.registry import get_loaders, DATASETS, DATASET_META
from models.classifier import build_classifier_B
from utils.metrics import compute_accuracy


def parse_args():
    p = argparse.ArgumentParser(description="ResNet-18 CIFAR-10 clean-image upper-bound baseline")
    p.add_argument("--dataset", type=str, default="cifar10", choices=DATASETS,
                   help="cifar10 (64x64) or imagenette (128x128). The run name "
                        "becomes resnet18_{dataset}_{run_tag}.")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--augment", action="store_true",
                   help="train-only RandomCrop+Flip (matches the joint-run recipe)")
    p.add_argument("--random_erasing", type=float, default=0.0,
                   help="Cutout probability (train-only). 0.25 matches the joint runs.")
    p.add_argument("--pretrained", action="store_true", default=True,
                   help="ImageNet-pretrained backbone (default True)")
    p.add_argument("--from_scratch", dest="pretrained", action="store_false",
                   help="random init instead of ImageNet weights")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--save_dir", type=str, default="./checkpoints")
    p.add_argument("--results_dir", type=str, default="./results")
    p.add_argument("--run_tag", type=str, default="cifar10_baseline")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="IB-ToC")
    return p.parse_args()


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None, use_amp=False):
    """One pass. Train when optimizer is given; else eval (no grad). Returns (loss, acc)."""
    train = optimizer is not None
    model.train(train)
    total_loss, total_correct, total_n = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in tqdm(loader, desc="train" if train else "eval", leave=False):
            x, y = x.to(device), y.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            bs = y.size(0)
            total_loss += loss.item() * bs
            total_correct += (logits.argmax(1) == y).sum().item()
            total_n += bs
    return total_loss / total_n, total_correct / total_n


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = not args.no_amp and device.type == "cuda"

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    run_name = f"resnet18_{args.dataset}_{args.run_tag}"
    print(f"Run: {run_name} | Device: {device} | AMP: {use_amp} | "
          f"pretrained={args.pretrained}")
    print(f"  epochs={args.epochs} bs={args.batch_size} lr={args.lr} wd={args.weight_decay} "
          f"label_smoothing={args.label_smoothing} augment={args.augment} "
          f"random_erasing={args.random_erasing}")

    if not args.no_wandb:
        import wandb
        wandb.init(project=args.wandb_project, name=run_name, config=vars(args),
                   tags=["resnet18_baseline", "upper_bound", "no_channel"])

    train_dl, val_dl, test_dl = get_loaders(
        args.dataset,
        data_root=args.data_root, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=args.seed,
        augment=args.augment, random_erasing=args.random_erasing,
    )

    if DATASET_META[args.dataset].get("kind", "image") == "iq":
        # No ImageNet analogue for IQ — 1-D ResNet from scratch (--pretrained
        # is irrelevant here). Checkpoint keeps the resnet18_ filename contract.
        from models.iq_teacher import build_iq_teacher
        model = build_iq_teacher(
            num_classes=DATASET_META[args.dataset]["num_classes"]).to(device)
    else:
        model = build_classifier_B(
            num_classes=DATASET_META[args.dataset]["num_classes"],
            pretrained=args.pretrained).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = lr_sched.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = GradScaler(enabled=use_amp)

    ckpt_path = os.path.join(args.save_dir, f"{run_name}.pt")
    csv_path = os.path.join(args.results_dir, f"{run_name}.csv")
    csv_file = open(csv_path, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["epoch", "train_loss", "train_acc", "val_acc", "lr"])

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, device, criterion,
                                    optimizer=optimizer, scaler=scaler, use_amp=use_amp)
        _, val_acc = run_epoch(model, val_dl, device, criterion, use_amp=use_amp)
        scheduler.step()
        cur_lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch:3d}/{args.epochs} | loss={tr_loss:.4f} "
              f"train_acc={tr_acc*100:.2f}% | val_acc={val_acc*100:.2f}%", flush=True)
        writer.writerow([epoch, tr_loss, tr_acc, val_acc, cur_lr])
        csv_file.flush()
        if not args.no_wandb:
            wandb.log({"epoch": epoch, "train/loss": tr_loss, "train/acc": tr_acc,
                       "val/acc": val_acc, "lr": cur_lr})

        if val_acc > best_val:
            best_val = val_acc
            torch.save({
                "state_dict": model.state_dict(),
                "config": {
                    "dataset": args.dataset,
                    "model": "resnet18", "pretrained": args.pretrained,
                    "epochs": args.epochs, "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "label_smoothing": args.label_smoothing,
                    "augment": args.augment, "random_erasing": args.random_erasing,
                    "image_size": DATASET_META[args.dataset].get("img_size"),
                    "num_classes": DATASET_META[args.dataset]["num_classes"], "seed": args.seed,
                },
                "epoch": epoch, "val_acc": val_acc,
            }, ckpt_path)

    csv_file.close()

    # Final: load best checkpoint, evaluate on the held-out TEST set.
    best = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best["state_dict"])
    _, test_acc = run_epoch(model, test_dl, device, criterion, use_amp=use_amp)

    if not args.no_wandb:
        wandb.log({"test/acc": test_acc, "best_val/acc": best_val})
        wandb.finish()

    # Completion marker matches the queue watcher grep ("training complete").
    print(f"Baseline training complete. Best val acc: {best_val*100:.1f}%. "
          f"Checkpoint: {ckpt_path}")
    print(f"Test acc: {test_acc*100:.1f}%")


if __name__ == "__main__":
    main()
