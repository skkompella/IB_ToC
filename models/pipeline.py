"""Full IB pipeline: VAE + AWGNChannel + classifier head.

Two concrete systems:
  SystemA — Compressed Classifier:  z_noisy → ClassifierA → y_hat
  SystemB — Reconstructed Classifier: z_noisy → decoder → x_hat → ResNet-18 → y_hat

KL is ALWAYS computed from (mu, logvar) output by the encoder.
NEVER recompute KL from z_noisy — channel noise teaches robustness through
CE/MSE gradients, not through the KL term.
"""

import torch
import torch.nn as nn

from models.vae import VAE
from models.channel import AWGNChannel


class SystemA(nn.Module):
    """Compressed classifier: encodes x → passes noisy latent to a classifier head.

    Forward returns (y_hat, mu, logvar, snr_used).
    VAE decoder is present but NOT used — freeze it during joint training.

    Args:
        vae:        VAE instance (encoder is used; decoder is frozen/unused)
        channel:    AWGNChannel (non-trainable)
        classifier: ClassifierA instance
    """

    def __init__(self, vae: VAE, channel: AWGNChannel, classifier: nn.Module):
        super().__init__()
        self.vae = vae
        self.channel = channel
        self.classifier = classifier

    def forward(self, x, snr_db=None):
        """
        Args:
            x:      input images [B, 3, 64, 64] in [0, 1]
            snr_db: fixed SNR for eval; None → sampled uniformly during training
        Returns:
            y_hat    [B, num_classes] — classification logits
            mu       [B, C, 4, 4]    — encoder mean (for KL)
            logvar   [B, C, 4, 4]    — encoder log-variance (for KL)
            snr_used float           — SNR value actually applied
        """
        mu, logvar = self.vae.encode(x)
        z = self.vae.reparameterize(mu, logvar)
        z_noisy, snr_used = self.channel(z, snr_db=snr_db)
        y_hat = self.classifier(z_noisy)
        return y_hat, mu, logvar, snr_used


class SystemB(nn.Module):
    """Reconstructed classifier: decodes noisy latent → classifies reconstructed image.

    Forward returns (y_hat, x_hat, mu, logvar, snr_used).
    All components (encoder, decoder, classifier) participate in joint training.

    Args:
        vae:        VAE instance (encoder + decoder both used)
        channel:    AWGNChannel (non-trainable)
        classifier: ResNet-18 (build_classifier_B)
    """

    def __init__(self, vae: VAE, channel: AWGNChannel, classifier: nn.Module):
        super().__init__()
        self.vae = vae
        self.channel = channel
        self.classifier = classifier

    def forward(self, x, snr_db=None):
        """
        Args:
            x:      input images [B, 3, 64, 64] in [0, 1]
            snr_db: fixed SNR for eval; None → sampled uniformly during training
        Returns:
            y_hat    [B, num_classes] — classification logits
            x_hat    [B, 3, 64, 64]  — reconstructed images (in [0, 1])
            mu       [B, C, 4, 4]    — encoder mean (for KL)
            logvar   [B, C, 4, 4]    — encoder log-variance (for KL)
            snr_used float           — SNR value actually applied
        """
        mu, logvar = self.vae.encode(x)
        z = self.vae.reparameterize(mu, logvar)
        z_noisy, snr_used = self.channel(z, snr_db=snr_db)
        x_hat = self.vae.decode(z_noisy)
        y_hat = self.classifier(x_hat)
        return y_hat, x_hat, mu, logvar, snr_used


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from models.classifier import ClassifierA, build_classifier_B

    print("Pipeline smoke check")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C = 128

    vae = VAE(latent_channels=C).to(device)
    channel = AWGNChannel().to(device)
    x = torch.randn(4, 3, 64, 64, device=device)

    # System A
    clf_a = ClassifierA(C).to(device)
    sys_a = SystemA(vae, channel, clf_a).to(device)
    sys_a.train()
    y_hat, mu, logvar, snr = sys_a(x)
    assert y_hat.shape == (4, 10), f"SystemA y_hat shape: {y_hat.shape}"
    assert mu.shape == (4, C, 4, 4)
    print(f"  SystemA: y_hat {y_hat.shape}, mu {mu.shape}, snr={snr:.1f}dB  OK")

    # System B
    clf_b = build_classifier_B(pretrained=False).to(device)
    sys_b = SystemB(vae, channel, clf_b).to(device)
    sys_b.train()
    y_hat_b, x_hat, mu_b, logvar_b, snr_b = sys_b(x)
    assert y_hat_b.shape == (4, 10)
    assert x_hat.shape == (4, 3, 64, 64)
    assert x_hat.min() >= 0 and x_hat.max() <= 1
    print(f"  SystemB: y_hat {y_hat_b.shape}, x_hat {x_hat.shape}, snr={snr_b:.1f}dB  OK")

    print("All checks passed.")
