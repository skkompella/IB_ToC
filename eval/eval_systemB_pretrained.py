"""System B zero-training baseline (Option 1): pretrained VAE + pretrained CIFAR ResNet-18.

Pipeline (NO training of anything):
    x (64x64, [0,1])
      -> VAE.encode -> (mu, logvar) -> reparameterize (=mu in eval) -> z [B,C,4,4]
      -> AWGN channel (L2 power-norm + noise at fixed SNR) -> z_noisy
      -> VAE.decode -> x_hat (64x64, [0,1])
      -> bilinear downsample 64 -> 32   (CIFAR ResNets are trained at native 32x32)
      -> CIFAR mean/std normalize
      -> pretrained ResNet-18 (huyvnphan/PyTorch_CIFAR10, ~93% clean) -> logits

Rationale: public CIFAR-10 ResNet-18 weights only exist at 32x32 (CIFAR-adapted stem:
3x3 conv1, no maxpool). Decoding to 64x64 then downsampling to 32x32 lets us reuse those
genuinely-strong frozen weights, isolating the VAE + channel as the variable under study.
This is the System-B upper bound before any joint training.

Also reports a CLEAN reference (test images straight to the ResNet at 32x32) = the
classifier's own ceiling, bounding how much the VAE+channel round-trip costs.

Usage:
    python eval/eval_systemB_pretrained.py --latent_channels 128 \
        --vae_checkpoint checkpoints/vae_C128_pretrained.pt
"""

import os
import sys
import csv
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cifar10 import get_cifar10_loaders
from models.vae import VAE
from models.channel import AWGNChannel

# A true ResNet-18 trained on CIFAR-10 (timm, 94.98% top-1). Weights only — we build the
# torchvision ResNet-18 with the CIFAR-adapted stem ourselves, so no repo code is executed.
EDADALTOCG_RESNET18_URL = (
    "https://huggingface.co/edadaltocg/resnet18_cifar10/resolve/main/pytorch_model.bin"
)

# CIFAR-10 normalization used by huyvnphan/PyTorch_CIFAR10 (applied on [0,1] tensors).
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2471, 0.2435, 0.2616)

SNR_SWEEP = [-20, -10, -3, 0, 1, 3, 5, 10, 20, float("inf")]


def build_cifar_resnet18(num_classes=10):
    """torchvision ResNet-18 with the CIFAR-adapted stem (3x3 conv1, no maxpool).

    This matches the architecture the public CIFAR-10 ResNet-18 checkpoints were trained
    with, so their state_dict loads cleanly. No external repo code is run.
    """
    model = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def _strip_prefixes(state_dict):
    """Drop common wrapper prefixes (module./model.) so keys match a bare torchvision net."""
    for prefix in ("module.", "model."):
        if all(k.startswith(prefix) for k in state_dict):
            state_dict = {k[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict


def _load_edadaltocg_resnet18(device):
    """True ResNet-18 (edadaltocg/resnet18_cifar10, ~94.98%): load weights into our CIFAR stem."""
    print(f"Loading pretrained classifier: edadaltocg/resnet18_cifar10 (true ResNet-18) ...")
    sd = torch.hub.load_state_dict_from_url(
        EDADALTOCG_RESNET18_URL, map_location=device, weights_only=True
    )
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = _strip_prefixes(sd)
    model = build_cifar_resnet18(num_classes=10)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Tolerate only benign mismatches (e.g. num_batches_tracked); fail loudly otherwise.
    hard_missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    hard_unexpected = [k for k in unexpected if not k.endswith("num_batches_tracked")]
    if hard_missing or hard_unexpected:
        raise RuntimeError(
            f"state_dict mismatch: missing={hard_missing[:6]} unexpected={hard_unexpected[:6]}"
        )
    return model, "edadaltocg/resnet18_cifar10 (true ResNet-18)"


def _load_chenyaofo_resnet56(device):
    """Fallback: CIFAR ResNet-56 via torch.hub (labeled honestly; not a ResNet-18)."""
    print("Loading pretrained classifier: chenyaofo/pytorch-cifar-models:cifar10_resnet56 ...")
    model = torch.hub.load(
        "chenyaofo/pytorch-cifar-models", "cifar10_resnet56",
        pretrained=True, trust_repo=True,
    )
    return model, "chenyaofo/pytorch-cifar-models:cifar10_resnet56 (ResNet-56 fallback)"


def load_pretrained_resnet(device):
    """Load a frozen CIFAR-10-pretrained classifier. Prefers a TRUE ResNet-18."""
    for loader_fn in (_load_edadaltocg_resnet18, _load_chenyaofo_resnet56):
        try:
            model, source = loader_fn(device)
            model = model.to(device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            print(f"  loaded {source}")
            return model, source
        except Exception as e:
            print(f"  failed: {type(e).__name__}: {e}")
            last_err = e
    raise RuntimeError(f"No pretrained CIFAR ResNet source reachable: {last_err}")


def classify_from_image01(x01, resnet, mean, std):
    """x01: [B,3,64,64] in [0,1] -> downsample to 32 -> normalize -> ResNet logits."""
    x32 = F.interpolate(x01, size=32, mode="bilinear", align_corners=False)
    x32 = (x32 - mean) / std
    return resnet(x32)


@torch.no_grad()
def eval_clean_reference(test_dl, resnet, device, mean, std):
    correct, total = 0, 0
    for x, y in test_dl:
        x, y = x.to(device), y.to(device)
        logits = classify_from_image01(x, resnet, mean, std)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


@torch.no_grad()
def eval_systemB_at_snr(test_dl, vae, channel, resnet, device, mean, std, snr_db):
    correct, total = 0, 0
    for x, y in test_dl:
        x, y = x.to(device), y.to(device)
        mu, logvar = vae.encode(x)
        z = vae.reparameterize(mu, logvar)          # = mu in eval (deterministic)
        z_noisy, _ = channel(z, snr_db=snr_db)       # L2 power-norm + AWGN inside
        x_hat = vae.decode(z_noisy)                  # [B,3,64,64] in [0,1]
        logits = classify_from_image01(x_hat, resnet, mean, std)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def parse_args():
    p = argparse.ArgumentParser(description="System B zero-training baseline (pretrained VAE + pretrained ResNet)")
    p.add_argument("--latent_channels", type=int, default=128, choices=[4, 8, 16, 32, 64, 128])
    p.add_argument("--vae_checkpoint", type=str, default=None,
                   help="defaults to checkpoints/vae_C{C}_pretrained.pt")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--results_dir", type=str, default="./results")
    p.add_argument("--tag", type=str, default="systemB_pretrained")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C = args.latent_channels
    vae_ckpt = args.vae_checkpoint or f"checkpoints/vae_C{C}_pretrained.pt"
    print(f"Device: {device} | C={C} | VAE: {vae_ckpt}")

    mean = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)

    # Pretrained VAE (frozen, eval mode -> deterministic latent = mu).
    vae = VAE(latent_channels=C).to(device)
    ckpt = torch.load(vae_ckpt, map_location=device, weights_only=True)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    print(f"Loaded VAE from {vae_ckpt}")

    channel = AWGNChannel().to(device)
    resnet, source = load_pretrained_resnet(device)

    _, _, test_dl = get_cifar10_loaders(
        data_root=args.data_root, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=args.seed, augment=False,
    )

    # Clean reference: classifier ceiling on this data domain (no VAE, no channel).
    clean_acc = eval_clean_reference(test_dl, resnet, device, mean, std)
    print(f"\nCLEAN reference (test img -> 32x32 -> ResNet): {clean_acc*100:.2f}%  [{source}]")

    # System B SNR sweep.
    os.makedirs(args.results_dir, exist_ok=True)
    csv_path = os.path.join(args.results_dir, f"eval_{args.tag}_C{C}.csv")
    rows = []
    print("\nSystem B (pretrained VAE + pretrained ResNet) — accuracy vs SNR:")
    for snr in SNR_SWEEP:
        acc = eval_systemB_at_snr(test_dl, vae, channel, resnet, device, mean, std, snr)
        snr_label = "inf" if snr == float("inf") else snr
        print(f"  SNR={str(snr_label):>4} dB : {acc*100:.2f}%")
        rows.append([snr_label, acc])

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr_db", "accuracy"])
        w.writerow(["clean_ref", clean_acc])
        for r in rows:
            w.writerow(r)
    print(f"\nWrote {csv_path}")
    print(f"Classifier source: {source}")


if __name__ == "__main__":
    main()
