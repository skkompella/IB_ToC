"""Part A: evaluate a community CIFAR-10-pretrained ResNet-18 (no training).

This is a *literature reference* number for the paper's upper-bound discussion. These
public checkpoints use a CIFAR-adapted stem (3x3 conv, no maxpool) and expect NATIVE
32x32 inputs with their own normalization — so they are evaluated in their native
domain, NOT the project's 64x64 pipeline domain. The result is therefore a reference,
not strictly apples-to-apples with the System-A bottleneck (which runs at 64x64 on a
seeded 40k/10k/10k split). The domain-matched topline is train/train_resnet_baseline.py.

Tries several sources in order and uses the first that loads:
  1. chenyaofo/pytorch-cifar-models  (CIFAR ResNets: resnet20/56 — labeled as such)
  2. edadaltocg/resnet18_cifar10      (a true ResNet-18, ~95%)
  3. huyvnphan/PyTorch_CIFAR10        (ResNet-18 state_dict, ~93%)

Usage:
    python eval/eval_external_resnet.py
"""

import os
import sys

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.metrics import compute_accuracy

# Standard CIFAR-10 normalization used by virtually all public CIFAR checkpoints.
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def get_cifar10_test_loader(data_root, batch_size=256, num_workers=4):
    """Native 32x32 CIFAR-10 TEST set with standard normalization (no resize)."""
    tfm = T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])
    test_set = torchvision.datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=tfm
    )
    return DataLoader(test_set, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


def try_load_chenyaofo():
    """CIFAR ResNets (resnet20/56). NOT resnet18 — labeled honestly."""
    model = torch.hub.load("chenyaofo/pytorch-cifar-models",
                           "cifar10_resnet56", pretrained=True, trust_repo=True)
    return model, "chenyaofo/pytorch-cifar-models:cifar10_resnet56 (CIFAR ResNet-56, not ResNet-18)"


def try_load_edadaltocg():
    """A true ResNet-18 trained on CIFAR-10 (CIFAR-adapted stem)."""
    model = torch.hub.load("edadaltocg/detectors", "resnet18_cifar10",
                           pretrained=True, trust_repo=True)
    return model, "edadaltocg/detectors:resnet18_cifar10 (ResNet-18)"


def try_load_huyvnphan():
    """ResNet-18 state_dict from huyvnphan/PyTorch_CIFAR10 (downloaded weights)."""
    model = torch.hub.load("huyvnphan/PyTorch_CIFAR10", "resnet18",
                           pretrained=True, trust_repo=True)
    return model, "huyvnphan/PyTorch_CIFAR10:resnet18 (ResNet-18)"


def main():
    data_root = os.environ.get("IB_DATA_ROOT", "./data")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    sources = [try_load_edadaltocg, try_load_huyvnphan, try_load_chenyaofo]
    model, source = None, None
    for loader_fn in sources:
        try:
            print(f"Attempting source: {loader_fn.__name__} ...")
            model, source = loader_fn()
            print(f"  loaded: {source}")
            break
        except Exception as e:  # network restricted, repo moved, API change, etc.
            print(f"  failed: {type(e).__name__}: {e}")

    if model is None:
        print("\nNo external CIFAR-10 ResNet-18 source was reachable. "
              "Skipping Part A — the domain-matched 50-epoch fine-tune "
              "(train/train_resnet_baseline.py) is the number to use.")
        return

    model = model.to(device).eval()
    test_dl = get_cifar10_test_loader(data_root)

    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
    acc = 100.0 * correct / total

    print("\n" + "=" * 64)
    print(f"External CIFAR-10 ResNet-18 ({source}) test acc: {acc:.2f}%")
    print("NOTE: native 32x32 + standard test set — literature reference, NOT measured")
    print("      through the project's 64x64 pipeline / seeded split. See Part B for the")
    print("      domain-matched topline.")
    print("=" * 64)


if __name__ == "__main__":
    main()
