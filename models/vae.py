"""VAE with ResNet-UNet architecture.

Modeled after pi-tau/vae (github.com/pi-tau/vae), with the following modifications
for this project:
  - 4 downsampling groups instead of 3 (handles 64×64 input → 4×4 spatial latent)
  - Encoder head: Conv2d(256, 2*C, 1) instead of AdaptiveAvgPool + Flatten + Linear
    → spatial latent [B, C, 4, 4] (not a flat vector)
  - Decoder head: Conv2d(C, 256, 1) instead of Linear + Unflatten
    → starts from spatial [B, C, 4, 4]
  - Decoder output: Sigmoid for [0, 1] range (input images normalized to [0,1])
  - logvar convention (CLAUDE.md spec): logvar = log(sigma^2); reparameterize uses
    z = mu + eps * exp(0.5 * logvar). pi-tau uses log_std; we keep logvar throughout.
"""

import torch
import torch.nn as nn


class PositionalNorm(nn.LayerNorm):
    """LayerNorm applied over the channel dimension for 4-D (B, C, H, W) tensors.

    Transposes C to the last dim, applies standard LayerNorm, transposes back.
    Source: arxiv.org/abs/1907.04312
    """

    def forward(self, x):
        x = x.permute(0, 2, 3, 1).contiguous()
        out = super().forward(x)
        return out.permute(0, 3, 1, 2).contiguous()


class ResBlock(nn.Module):
    """Bottleneck residual block from pi-tau/vae (networks.py).

    Pre-activation style: PositionalNorm + ReLU before each conv.
    Bottleneck: 1×1 reduce → 3×3 (or 4×4 transposed for upscale) → 1×1 expand.
    Skip connection adapts shape if channels or spatial dims change.

    Args:
        in_chan:  input channels
        out_chan: output channels
        scale:    "same" | "downscale" | "upscale"
                  downscale: stride-2 Conv2d
                  upscale:   ConvTranspose2d(kernel=4, stride=2)
    """

    def __init__(self, in_chan, out_chan, scale="same"):
        super().__init__()
        assert scale in ("same", "downscale", "upscale")

        if scale == "same":
            bottleneck = nn.Conv2d(in_chan // 2, in_chan // 2, kernel_size=3, padding="same")
            stride = 1
        elif scale == "downscale":
            bottleneck = nn.Conv2d(in_chan // 2, in_chan // 2, kernel_size=3, stride=2, padding=1)
            stride = 2
        else:  # upscale
            bottleneck = nn.ConvTranspose2d(in_chan // 2, in_chan // 2, kernel_size=4, stride=2, padding=1)
            stride = 1

        self.block = nn.Sequential(
            PositionalNorm(in_chan),
            nn.ReLU(),
            nn.Conv2d(in_chan, in_chan // 2, kernel_size=1),
            PositionalNorm(in_chan // 2),
            nn.ReLU(),
            bottleneck,
            PositionalNorm(in_chan // 2),
            nn.ReLU(),
            nn.Conv2d(in_chan // 2, out_chan, kernel_size=1),
        )

        self.skip = nn.Identity()
        if in_chan != out_chan or scale == "downscale":
            self.skip = nn.Sequential(
                PositionalNorm(in_chan),
                nn.ReLU(),
                nn.Conv2d(in_chan, out_chan, kernel_size=1, stride=stride),
            )
        if scale == "upscale":
            self.skip = nn.Sequential(
                PositionalNorm(in_chan),
                nn.ReLU(),
                nn.Conv2d(in_chan, out_chan, kernel_size=1),
                nn.Upsample(scale_factor=2, mode="nearest"),
            )

    def forward(self, x):
        return self.block(x) + self.skip(x)


class Encoder(nn.Module):
    """Encodes [B, 3, 64, 64] → (mu, logvar) each [B, C, 4, 4].

    4 downsampling groups (vs 3 in pi-tau's original for 32×32).
    Head uses Conv2d(256, 2*C, 1) instead of AdaptiveAvgPool + Linear.
    """

    def __init__(self, latent_channels: int):
        super().__init__()
        C = latent_channels

        self.net = nn.Sequential(
            # Stem: 64×64
            nn.Conv2d(3, 32, kernel_size=3, padding="same"),

            # Group 1: 64×64 → 32×32
            ResBlock(32, 64, scale="downscale"),
            ResBlock(64, 64),
            ResBlock(64, 64),
            ResBlock(64, 64),

            # Group 2: 32×32 → 16×16
            ResBlock(64, 128, scale="downscale"),
            ResBlock(128, 128),
            ResBlock(128, 128),
            ResBlock(128, 128),

            # Group 3: 16×16 → 8×8
            ResBlock(128, 256, scale="downscale"),
            ResBlock(256, 256),
            ResBlock(256, 256),
            ResBlock(256, 256),

            # Group 4: 8×8 → 4×4  (extra group for 64×64 input)
            ResBlock(256, 256, scale="downscale"),
            ResBlock(256, 256),
            ResBlock(256, 256),
            ResBlock(256, 256),

            # Head: spatial → [B, 2*C, 4, 4]
            PositionalNorm(256),
            nn.ReLU(),
            nn.Conv2d(256, 2 * C, kernel_size=1),
        )

    def forward(self, x):
        out = self.net(x)
        mu, logvar = torch.chunk(out, chunks=2, dim=1)
        return mu, logvar


class Decoder(nn.Module):
    """Decodes [B, C, 4, 4] → [B, 3, 64, 64] in [0, 1].

    4 upsampling groups (mirror of Encoder).
    Head uses Conv2d(C, 256, 1) instead of Linear + Unflatten.
    """

    def __init__(self, latent_channels: int):
        super().__init__()
        C = latent_channels

        self.net = nn.Sequential(
            # Head: [B, C, 4, 4] → [B, 256, 4, 4]
            nn.Conv2d(C, 256, kernel_size=1),

            # Group 1: 4×4 → 8×8
            ResBlock(256, 256, scale="upscale"),
            ResBlock(256, 256),
            ResBlock(256, 256),
            ResBlock(256, 256),

            # Group 2: 8×8 → 16×16
            ResBlock(256, 128, scale="upscale"),
            ResBlock(128, 128),
            ResBlock(128, 128),
            ResBlock(128, 128),

            # Group 3: 16×16 → 32×32
            ResBlock(128, 64, scale="upscale"),
            ResBlock(64, 64),
            ResBlock(64, 64),
            ResBlock(64, 64),

            # Group 4: 32×32 → 64×64
            ResBlock(64, 32, scale="upscale"),
            ResBlock(32, 32),
            ResBlock(32, 32),
            ResBlock(32, 32),

            # Inverse stem: [B, 32, 64, 64] → [B, 3, 64, 64]
            PositionalNorm(32),
            nn.ReLU(),
            nn.Conv2d(32, 3, kernel_size=3, padding="same"),
            nn.Sigmoid(),  # output in [0, 1] to match input normalization
        )

    def forward(self, z):
        return self.net(z)


class VAE(nn.Module):
    """Variational Autoencoder with spatial latent [B, C, 4, 4].

    Args:
        latent_channels: C, the number of latent channels. Sweep over {16, 32, 64, 128}.

    API:
        encode(x)          → (mu, logvar), each [B, C, 4, 4]
        decode(z)          → x_hat [B, 3, 64, 64] in [0, 1]
        reparameterize(mu, logvar) → z [B, C, 4, 4]
        forward(x)         → (x_hat, mu, logvar)
    """

    def __init__(self, latent_channels: int = 128):
        super().__init__()
        self.latent_channels = latent_channels
        self.encoder = Encoder(latent_channels)
        self.decoder = Decoder(latent_channels)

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
    import sys
    print("VAE shape sanity check")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for C in [16, 32, 64, 128]:
        model = VAE(latent_channels=C).to(device)
        x = torch.randn(2, 3, 64, 64, device=device)

        model.train()
        x_hat, mu, logvar = model(x)
        assert mu.shape == (2, C, 4, 4), f"mu shape {mu.shape}"
        assert logvar.shape == (2, C, 4, 4), f"logvar shape {logvar.shape}"
        assert x_hat.shape == (2, 3, 64, 64), f"x_hat shape {x_hat.shape}"
        assert x_hat.min() >= 0.0 and x_hat.max() <= 1.0, "decoder output not in [0,1]"

        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  C={C:3d}: mu {mu.shape}, x_hat {x_hat.shape}, params={n_params:.1f}M  OK")

    print("All checks passed.")
