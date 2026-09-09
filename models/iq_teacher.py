"""1-D ResNet teacher for RadioML AMC — the KD teacher for the IQ pipeline.

Modeled on the residual network of O'Shea, Roy & Clancy, "Over-the-Air Deep
Learning Based Radio Signal Classification" (IEEE JSTSP 2018) — the canonical
RadioML 2018.01A reference architecture — widened to 64 filters with a GAP
head. Trained FROM SCRATCH on clean IQ frames (there is no ImageNet analogue
for IQ), then frozen as the clean-signal KD teacher, playing the exact role
build_classifier_B (ResNet-18) plays for the image datasets.

NOTE: joint_vib.py locates the teacher at checkpoints/resnet18_{dataset}_teacher.pt.
That "resnet18_" prefix is a filename CONTRACT, not the architecture — for
--dataset radioml the file holds this 1-D ResNet's state dict.
"""

import torch
import torch.nn as nn


class _ResUnit1d(nn.Module):
    """Conv-BN-ReLU-Conv-BN with identity skip, ReLU after the add."""

    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=3, padding=1),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Conv1d(width, width, kernel_size=3, padding=1),
            nn.BatchNorm1d(width),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.body(x) + x)


class _ResStack1d(nn.Module):
    """Conv + 2 residual units + MaxPool(2) — one O'Shea residual stack."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=3, padding=1),
            _ResUnit1d(width),
            _ResUnit1d(width),
            nn.MaxPool1d(2),
        )

    def forward(self, x):
        return self.net(x)


class IQResNet(nn.Module):
    """[B, 2, 1024] → logits [B, num_classes]. 6 stacks: length 1024 → 16."""

    def __init__(self, num_classes: int = 24, width: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, width, kernel_size=3, padding=1),
            nn.BatchNorm1d(width),
            nn.ReLU(),
        )
        self.stacks = nn.Sequential(*[_ResStack1d(width) for _ in range(6)])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(width, num_classes),
        )

    def forward(self, x):
        return self.head(self.stacks(self.stem(x)))


def build_iq_teacher(num_classes: int = 24):
    """Factory mirroring build_classifier_B's role for the IQ modality."""
    return IQResNet(num_classes=num_classes)


if __name__ == "__main__":
    print("IQResNet shape sanity check")
    model = build_iq_teacher(24)
    x = torch.randn(4, 2, 1024)
    logits = model(x)
    assert logits.shape == (4, 24), logits.shape
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  logits {tuple(logits.shape)}, {n_params:.2f}M params")
    print("IQResNet OK.")
