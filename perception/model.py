"""Learned-BEV models (Phase 4 step 4, D-052).

PillarUNet: 7 pillar-feature channels on the 160 x 96 grid -> 2 logits per cell (vehicles, pedestrians). A plain
4-level U-Net: the encoder sees ~32 m context at the bottleneck (10 x 6 cells of 8 m), enough to tell a car's
outline from a wall; skip connections keep 0.5 m detail for pedestrians (2 x 2 cells).

LightNet: ResNet-18 (ImageNet-pretrained) on the 448 x 224 narrow camera -> stop / go / none for the light that
governs our lane. Separate from the U-Net (D-051 revision): different input, and the light needs image texture
(colour), not geometry.
"""

from __future__ import annotations

import torch
from torch import nn


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class PillarUNet(nn.Module):
    def __init__(self, in_ch: int = 7, out_ch: int = 2, base: int = 32):
        super().__init__()
        w = [base, base * 2, base * 4, base * 8, base * 16]
        self.downs = nn.ModuleList([_block(in_ch, w[0])] + [_block(w[i], w[i + 1]) for i in range(4)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(w[i + 1], w[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([_block(2 * w[i], w[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(w[0], out_ch, 1)
        nn.init.constant_(self.head.bias, -4.0)  # objects cover ~2 % of cells: start near the prior (sigmoid ≈ 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, d in enumerate(self.downs):
            x = d(x if i == 0 else nn.functional.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.ups, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)


class LightNet(nn.Module):
    def __init__(self, n_classes: int = 3, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
