"""Classifier heads for System A and System B.

System A — ClassifierA:
    Operates directly on the noisy spatial latent z_noisy [B, C, 4, 4].
    Four selectable architectures (via `arch`):
        flatten_mlp   — naive Flatten + MLP baseline (matches prior implementation)
        conv_se_gap   — 1x1 conv + squeeze-excite + GAP (lightweight, recommended)
        cbam_conv     — 3x3 conv + CBAM channel+spatial attention + GAP
        resblock_head — 2x ResNet blocks + GAP (strongest spatial processing)
    All four share the forward signature: forward(z_noisy) -> logits [B, num_classes].

System B — build_classifier_B:
    ResNet-18 pretrained on ImageNet, fine-tune ALL layers.
    Operates on reconstructed images x_hat [B, 3, 64, 64]. UNCHANGED.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ----------------------------------------------------------------------------
# Reusable attention / residual building blocks
# ----------------------------------------------------------------------------
class SqueezeExcite(nn.Module):
    """Squeeze-and-Excitation block (Hu et al. 2018).

    Learns a per-channel scalar weight in [0, 1] that re-weights the feature
    map before global pooling — lets the head suppress noisy channels.

    Args:
        channels: number of input channels C
        reduction: bottleneck width (default max(C//4, 8))
    """

    def __init__(self, channels: int, reduction: int = None):
        super().__init__()
        if reduction is None:
            reduction = max(channels // 4, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, reduction),
            nn.ReLU(inplace=True),
            nn.Linear(reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x)              # [B, C, 1, 1]
        w = self.fc(w)               # [B, C]
        w = w.view(b, c, 1, 1)       # [B, C, 1, 1]
        return x * w


class _ChannelAttention(nn.Module):
    """CBAM channel attention: shared MLP over avg- and max-pooled spatial features."""

    def __init__(self, channels: int, reduction: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, reduction),
            nn.ReLU(inplace=True),
            nn.Linear(reduction, channels),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        avg = F.adaptive_avg_pool2d(x, 1).view(b, c)   # [B, C]
        mx = F.adaptive_max_pool2d(x, 1).view(b, c)    # [B, C]
        attn = self.mlp(avg) + self.mlp(mx)            # [B, C]
        attn = torch.sigmoid(attn).view(b, c, 1, 1)
        return x * attn


class _SpatialAttention(nn.Module):
    """CBAM spatial attention: avg+max over channels -> conv -> sigmoid."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=padding, bias=False)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)       # [B, 1, H, W]
        mx = torch.max(x, dim=1, keepdim=True)[0]      # [B, 1, H, W]
        attn = torch.cat([avg, mx], dim=1)             # [B, 2, H, W]
        attn = torch.sigmoid(self.conv(attn))          # [B, 1, H, W]
        return x * attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al. 2018): channel then spatial.

    Args:
        channels: input channels C
        reduction: channel-attention bottleneck (clamped to min(16, max(C//4, 4)))
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduction = min(16, max(channels // 4, 4))
        self.channel_attention = _ChannelAttention(channels, reduction)
        self.spatial_attention = _SpatialAttention(kernel_size=7)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class ResBlock(nn.Module):
    """Residual block with two 3x3 convs (no spatial downsampling).

    `downsample=True` reduces channels (in_ch -> out_ch); the skip path then
    uses a 1x1 conv + BN to match the output channel count. Spatial resolution
    is preserved throughout (the 4x4 latent is too small to downsample).

    Args:
        in_ch: input channels
        out_ch: output channels
        downsample: if True (or in_ch != out_ch), project the skip connection
    """

    def __init__(self, in_ch: int, out_ch: int, downsample: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        if downsample or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


# ----------------------------------------------------------------------------
# Architecture 0 — FlattenMLP (baseline, prior implementation equivalent)
# ----------------------------------------------------------------------------
class _FlattenMLP(nn.Module):
    """z_noisy [B, C, 4, 4] -> Flatten -> Linear(C*16, hidden_dim) -> BN -> ReLU
    -> Dropout -> Linear(hidden_dim, num_classes).

    hidden_dim and dropout are constructor args so the head can be regularized
    (e.g. hidden_dim=256, dropout=0.5) without touching the baseline defaults
    (hidden_dim=512, dropout=0.3 reproduce the prior implementation exactly)."""

    def __init__(self, latent_channels: int, num_classes: int = 10,
                 hidden_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        flat_dim = latent_channels * 4 * 4
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, z_noisy):
        return self.net(z_noisy)


# ----------------------------------------------------------------------------
# Architecture 1 — ConvSEGAP (1x1 conv + squeeze-excite + GAP)
# ----------------------------------------------------------------------------
class _ConvSEGAP(nn.Module):
    """1x1 conv channel mixing -> SE re-weighting -> GAP -> MLP classifier."""

    def __init__(self, latent_channels: int, num_classes: int = 10):
        super().__init__()
        C = latent_channels
        self.conv = nn.Conv2d(C, C, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(C)
        self.relu = nn.ReLU(inplace=True)
        self.se = SqueezeExcite(C, reduction=max(C // 4, 8))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(C, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, z_noisy):
        x = self.relu(self.bn(self.conv(z_noisy)))
        x = self.se(x)
        x = self.gap(x)
        return self.classifier(x)


# ----------------------------------------------------------------------------
# Architecture 2 — CBAMConv (channel + spatial attention)
# ----------------------------------------------------------------------------
class _CBAMConv(nn.Module):
    """3x3 conv spatial mixing -> CBAM -> 1x1 channel reduction -> GAP -> Linear."""

    def __init__(self, latent_channels: int, num_classes: int = 10):
        super().__init__()
        C = latent_channels
        C_red = max(C // 2, 1)
        self.conv = nn.Conv2d(C, C, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(C)
        self.relu = nn.ReLU(inplace=True)
        self.cbam = CBAM(C)
        self.reduce = nn.Conv2d(C, C_red, kernel_size=1, bias=False)
        self.bn_red = nn.BatchNorm2d(C_red)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(C_red, num_classes)

    def forward(self, z_noisy):
        x = self.relu(self.bn(self.conv(z_noisy)))
        x = self.cbam(x)
        x = self.relu(self.bn_red(self.reduce(x)))
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


# ----------------------------------------------------------------------------
# Architecture 3 — ResBlockHead (residual spatial processing)
# ----------------------------------------------------------------------------
class _ResBlockHead(nn.Module):
    """2 residual blocks (same channels, then channel reduction) -> GAP -> Linear."""

    def __init__(self, latent_channels: int, num_classes: int = 10):
        super().__init__()
        C = latent_channels
        C_red = max(C // 2, 1)
        self.block1 = ResBlock(C, C, downsample=False)
        self.block2 = ResBlock(C, C_red, downsample=True)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(C_red, num_classes)

    def forward(self, z_noisy):
        x = self.block1(z_noisy)
        x = self.block2(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


# ----------------------------------------------------------------------------
# Architecture 4 — GAPLinear (non-parametric control)
# ----------------------------------------------------------------------------
class _GAPLinear(nn.Module):
    """Non-parametric control: GAP over the 4x4 latent -> single linear layer.

    No hidden layers, no non-linearities. At C=128: 128*10 + 10 = 1,290 params.
    Physically incapable of memorizing the dataset — forces the ENCODER to make
    the latent linearly separable across the channel dimension."""

    def __init__(self, latent_channels: int, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),   # [B, C, 4, 4] -> [B, C, 1, 1]
            nn.Flatten(),              # [B, C]
            nn.Linear(latent_channels, num_classes),
        )

    def forward(self, z_noisy):
        return self.net(z_noisy)


# ----------------------------------------------------------------------------
# Public dispatcher
# ----------------------------------------------------------------------------
_ARCHITECTURES = {
    "flatten_mlp": _FlattenMLP,
    "conv_se_gap": _ConvSEGAP,
    "cbam_conv": _CBAMConv,
    "resblock_head": _ResBlockHead,
    "gap_linear": _GAPLinear,
}


class ClassifierA(nn.Module):
    """Classify from noisy spatial latent z_noisy [B, C, 4, 4].

    Wrapper that instantiates the selected architecture. All architectures
    share the same forward() signature.

    Args:
        latent_channels: C — number of VAE latent channels (must match the VAE)
        num_classes: number of output classes (default 10)
        arch: one of ['flatten_mlp', 'conv_se_gap', 'cbam_conv', 'resblock_head',
              'gap_linear']
    """

    def __init__(self, latent_channels: int, num_classes: int = 10,
                 arch: str = "conv_se_gap", **arch_kwargs):
        super().__init__()
        if arch not in _ARCHITECTURES:
            raise ValueError(
                f"Unknown arch '{arch}'. Choices: {list(_ARCHITECTURES)}"
            )
        self.arch = arch
        # arch_kwargs (e.g. hidden_dim, dropout) are forwarded to the selected
        # sub-module. Only _FlattenMLP accepts extra kwargs; callers must pass
        # them only for that arch (the other three take just latent_channels,
        # num_classes).
        self.model = _ARCHITECTURES[arch](latent_channels, num_classes, **arch_kwargs)

    def forward(self, z_noisy):
        """Args: z_noisy [B, C, H, W] (or [B, C, L] for a 1-D IQ latent,
        viewed as [B, C, L, 1] — conv_se_gap/gap_linear are 1x1-conv + GAP,
        so they are layout-agnostic). Returns: logits [B, num_classes]."""
        if z_noisy.dim() == 3:
            z_noisy = z_noisy.unsqueeze(-1)
        return self.model(z_noisy)


def build_classifier_B(num_classes: int = 10, pretrained: bool = True):
    """ResNet-18 classifier for reconstructed images x_hat [B, 3, 64, 64].

    Replaces the final FC layer for `num_classes` outputs.
    Fine-tune ALL layers during joint VIB training (not just FC).

    Args:
        num_classes: output classes (10 for CIFAR-10)
        pretrained:  load ImageNet weights (True by default — strong init)
    Returns:
        nn.Module (ResNet-18 with modified FC)
    """
    weights = "IMAGENET1K_V1" if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


if __name__ == "__main__":
    print("ClassifierA architecture sanity check (C=128)")
    C = 128
    x = torch.randn(4, C, 4, 4)   # dummy batch

    for arch in ["flatten_mlp", "conv_se_gap", "cbam_conv", "resblock_head", "gap_linear"]:
        model = ClassifierA(latent_channels=C, arch=arch)
        out = model(x)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert out.shape == (4, 10), f"Wrong output shape for {arch}: {out.shape}"
        print(f"{arch:20s} | params: {n_params:>8,} | output: {tuple(out.shape)}")

    # Spot-check a small C — reduction clamps must not break.
    print("\nSmall-C check (C=4)")
    x4 = torch.randn(4, 4, 4, 4)
    for arch in ["flatten_mlp", "conv_se_gap", "cbam_conv", "resblock_head", "gap_linear"]:
        model = ClassifierA(latent_channels=4, arch=arch)
        out = model(x4)
        assert out.shape == (4, 10), f"Wrong output shape for {arch} (C=4): {out.shape}"
        print(f"{arch:20s} | output: {tuple(out.shape)}  OK")

    # ClassifierB unchanged
    clf_b = build_classifier_B(pretrained=False)
    y_b = clf_b(torch.rand(4, 3, 64, 64))
    assert y_b.shape == (4, 10)
    print("\nClassifierB (ResNet-18) OK. All checks passed.")
