"""1-D VAE for IQ signal frames — the Conv1d port of models/vae.py.

Same ResNet-UNet structure, bottleneck ResBlocks, and encode/decode/
reparameterize API as the image VAE, with three deliberate differences:
  - 6 downsampling groups instead of 4: [B, 2, 1024] → latent [B, C, 16],
    so k = 16*C channel symbols — identical symbol accounting to the image
    pipelines' [B, C, 4, 4] latent.
  - Input/output channels = 2 (I/Q).
  - Linear decoder output (no Sigmoid): IQ samples are signed and frames are
    unit-power normalized at extraction time, so MSE against the raw target
    is well-scaled.
"""

import torch
import torch.nn as nn


class PositionalNorm1d(nn.LayerNorm):
    """LayerNorm over the channel dim for 3-D (B, C, L) tensors.

    1-D analogue of models/vae.py PositionalNorm (arxiv.org/abs/1907.04312).
    """

    def forward(self, x):
        x = x.permute(0, 2, 1).contiguous()
        out = super().forward(x)
        return out.permute(0, 2, 1).contiguous()


class ResBlock1d(nn.Module):
    """Bottleneck residual block — Conv1d port of models/vae.py ResBlock.

    Pre-activation: PositionalNorm1d + ReLU before each conv.
    Bottleneck: 1-reduce → 3 (or transposed-4 for upscale) → 1-expand.

    Args:
        in_chan:  input channels
        out_chan: output channels
        scale:    "same" | "downscale" | "upscale"
    """

    def __init__(self, in_chan, out_chan, scale="same"):
        super().__init__()
        assert scale in ("same", "downscale", "upscale")

        if scale == "same":
            bottleneck = nn.Conv1d(in_chan // 2, in_chan // 2, kernel_size=3, padding="same")
            stride = 1
        elif scale == "downscale":
            bottleneck = nn.Conv1d(in_chan // 2, in_chan // 2, kernel_size=3, stride=2, padding=1)
            stride = 2
        else:  # upscale
            bottleneck = nn.ConvTranspose1d(in_chan // 2, in_chan // 2, kernel_size=4, stride=2, padding=1)
            stride = 1

        self.block = nn.Sequential(
            PositionalNorm1d(in_chan),
            nn.ReLU(),
            nn.Conv1d(in_chan, in_chan // 2, kernel_size=1),
            PositionalNorm1d(in_chan // 2),
            nn.ReLU(),
            bottleneck,
            PositionalNorm1d(in_chan // 2),
            nn.ReLU(),
            nn.Conv1d(in_chan // 2, out_chan, kernel_size=1),
        )

        self.skip = nn.Identity()
        if in_chan != out_chan or scale == "downscale":
            self.skip = nn.Sequential(
                PositionalNorm1d(in_chan),
                nn.ReLU(),
                nn.Conv1d(in_chan, out_chan, kernel_size=1, stride=stride),
            )
        if scale == "upscale":
            self.skip = nn.Sequential(
                PositionalNorm1d(in_chan),
                nn.ReLU(),
                nn.Conv1d(in_chan, out_chan, kernel_size=1),
                nn.Upsample(scale_factor=2, mode="nearest"),
            )

    def forward(self, x):
        return self.block(x) + self.skip(x)


def _group(in_chan, out_chan, scale):
    """1 scaling ResBlock + 3 same ResBlocks (the vae.py group pattern)."""
    return [
        ResBlock1d(in_chan, out_chan, scale=scale),
        ResBlock1d(out_chan, out_chan),
        ResBlock1d(out_chan, out_chan),
        ResBlock1d(out_chan, out_chan),
    ]


class Encoder1d(nn.Module):
    """Encodes [B, 2, 1024] → (mu, logvar), each [B, C, 16]. 6 stride-2 groups."""

    def __init__(self, latent_channels: int):
        super().__init__()
        C = latent_channels

        self.net = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=3, padding="same"),      # stem: 1024
            *_group(32, 64, "downscale"),      # 1024 → 512
            *_group(64, 128, "downscale"),     # 512 → 256
            *_group(128, 256, "downscale"),    # 256 → 128
            *_group(256, 256, "downscale"),    # 128 → 64
            *_group(256, 256, "downscale"),    # 64 → 32
            *_group(256, 256, "downscale"),    # 32 → 16
            PositionalNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 2 * C, kernel_size=1),
        )

    def forward(self, x):
        out = self.net(x)
        mu, logvar = torch.chunk(out, chunks=2, dim=1)
        return mu, logvar


class Decoder1d(nn.Module):
    """Decodes [B, C, 16] → [B, 2, 1024]. Linear output (signed IQ)."""

    def __init__(self, latent_channels: int):
        super().__init__()
        C = latent_channels

        self.net = nn.Sequential(
            nn.Conv1d(C, 256, kernel_size=1),
            *_group(256, 256, "upscale"),      # 16 → 32
            *_group(256, 256, "upscale"),      # 32 → 64
            *_group(256, 256, "upscale"),      # 64 → 128
            *_group(256, 128, "upscale"),      # 128 → 256
            *_group(128, 64, "upscale"),       # 256 → 512
            *_group(64, 32, "upscale"),        # 512 → 1024
            PositionalNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 2, kernel_size=3, padding="same"),
            # no activation: IQ is zero-mean and signed
        )

    def forward(self, z):
        return self.net(z)


class VAE1d(nn.Module):
    """VAE with 1-D latent [B, C, 16] for [B, 2, 1024] IQ frames.

    API (identical to models/vae.py VAE):
        encode(x)          → (mu, logvar), each [B, C, 16]
        decode(z)          → x_hat [B, 2, 1024]
        reparameterize(mu, logvar) → z (returns mu in eval mode)
        forward(x)         → (x_hat, mu, logvar)
    """

    def __init__(self, latent_channels: int = 32):
        super().__init__()
        self.latent_channels = latent_channels
        self.encoder = Encoder1d(latent_channels)
        self.decoder = Decoder1d(latent_channels)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def reparameterize(self, mu, logvar):
        if not self.training:
            return mu
        eps = torch.randn_like(mu)
        return mu + eps * torch.exp(0.5 * logvar)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar


if __name__ == "__main__":
    print("VAE1d shape sanity check")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for C in (8, 32):
        model = VAE1d(latent_channels=C).to(device)
        x = torch.randn(4, 2, 1024, device=device)
        x_hat, mu, logvar = model(x)
        assert mu.shape == (4, C, 16), mu.shape
        assert logvar.shape == (4, C, 16), logvar.shape
        assert x_hat.shape == (4, 2, 1024), x_hat.shape
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  C={C:3d}: latent {tuple(mu.shape)}, recon {tuple(x_hat.shape)}, "
              f"{n_params:.1f}M params")
    print("VAE1d OK.")
