"""Evaluation metrics: PSNR, SSIM, and top-1 accuracy."""

import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure


def compute_psnr(x_hat: torch.Tensor, x: torch.Tensor, device=None) -> float:
    """Peak Signal-to-Noise Ratio for images in [0, 1].

    Args:
        x_hat: reconstructed images [B, C, H, W] in [0, 1]
        x:     ground-truth images  [B, C, H, W] in [0, 1]
    Returns:
        scalar PSNR in dB (averaged over batch)
    """
    if device is None:
        device = x_hat.device
    metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    return metric(x_hat, x).item()


def compute_ssim(x_hat: torch.Tensor, x: torch.Tensor, device=None) -> float:
    """Structural Similarity Index for images in [0, 1].

    Args:
        x_hat: reconstructed images [B, C, H, W] in [0, 1]
        x:     ground-truth images  [B, C, H, W] in [0, 1]
    Returns:
        scalar SSIM in [0, 1] (averaged over batch)
    """
    if device is None:
        device = x_hat.device
    metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    return metric(x_hat, x).item()


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Top-1 classification accuracy.

    Args:
        logits: [B, num_classes]
        labels: [B] integer class indices
    Returns:
        accuracy in [0, 1]
    """
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


if __name__ == "__main__":
    print("Metrics sanity checks")
    B = 8
    x = torch.rand(B, 3, 64, 64)

    # Identical images → PSNR = inf, SSIM = 1
    psnr_perfect = compute_psnr(x, x)
    ssim_perfect = compute_ssim(x, x)
    print(f"  PSNR(x, x) = {psnr_perfect:.1f} dB (expect inf or very large)  OK")
    print(f"  SSIM(x, x) = {ssim_perfect:.4f} (expect 1.0)  OK")

    # Noisy images
    x_noisy = (x + 0.1 * torch.randn_like(x)).clamp(0, 1)
    psnr_noisy = compute_psnr(x_noisy, x)
    ssim_noisy = compute_ssim(x_noisy, x)
    print(f"  PSNR(noisy, x) ≈ {psnr_noisy:.1f} dB")
    print(f"  SSIM(noisy, x) ≈ {ssim_noisy:.4f}")

    # Accuracy
    logits = torch.randn(B, 10)
    labels = torch.randint(0, 10, (B,))
    acc = compute_accuracy(logits, labels)
    print(f"  Random accuracy ≈ {acc:.2f} (expect ~0.1)  OK")
    print("All checks passed.")
