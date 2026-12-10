"""Oriented-convolution 3D blocks and a residual U-Net for thin tubular structures.

Inspired by Dynamic Snake Convolution and Strip Pooling: elongated axial kernels run beside a
3x3x3 kernel. Interface: [B, C_in, D, H, W] -> [B, feat_dim, D, H, W].
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectionalConv3d(nn.Module):
    """Sum of a 3x3x3 conv and (k,1,1)/(1,k,1)/(1,1,k) axial convs, then GN and LeakyReLU."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 7):
        super().__init__()
        pad = k // 2
        self.iso = nn.Conv3d(in_ch, out_ch, 3, padding=1)
        self.dz = nn.Conv3d(in_ch, out_ch, (k, 1, 1), padding=(pad, 0, 0))
        self.dy = nn.Conv3d(in_ch, out_ch, (1, k, 1), padding=(0, pad, 0))
        self.dx = nn.Conv3d(in_ch, out_ch, (1, 1, k), padding=(0, 0, pad))
        self.norm = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.iso(x) + self.dz(x) + self.dy(x) + self.dx(x)
        return self.act(self.norm(h))


class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 7):
        super().__init__()
        self.c1 = DirectionalConv3d(in_ch, out_ch, k)
        self.c2 = DirectionalConv3d(out_ch, out_ch, k)
        self.skip = (nn.Identity() if in_ch == out_ch
                     else nn.Conv3d(in_ch, out_ch, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2(self.c1(x)) + self.skip(x)


class TubularUNet(nn.Module):
    """Residual 3D U-Net with oriented convolutions; keeps the bottleneck in self.bottleneck."""

    def __init__(self, in_channels: int, feat_dim: int,
                 features: tuple[int, ...] = (32, 64, 128, 256),
                 k: int = 7):
        super().__init__()
        self.stem = _ResBlock(in_channels, features[0], k)
        self.downs = nn.ModuleList()
        self.down_pool = nn.ModuleList()
        for i in range(len(features) - 1):
            self.down_pool.append(nn.Conv3d(features[i], features[i], 2, stride=2))
            self.downs.append(_ResBlock(features[i], features[i + 1], k))
        self.ups = nn.ModuleList()
        self.up_samp = nn.ModuleList()
        for i in range(len(features) - 1, 0, -1):
            self.up_samp.append(
                nn.ConvTranspose3d(features[i], features[i - 1], 2, stride=2))
            self.ups.append(_ResBlock(2 * features[i - 1], features[i - 1], k))
        self.out_proj = nn.Conv3d(features[0], feat_dim, 1)
        self.bottleneck: torch.Tensor | None = None
        self.bottleneck_ch = features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        h = self.stem(x)
        skips.append(h)
        for pool, blk in zip(self.down_pool, self.downs):
            h = blk(pool(h))
            skips.append(h)
        self.bottleneck = h                      # [B, features[-1], d, h, w]
        skips = skips[:-1]                        # the last one is the bottleneck
        for up, blk, skip in zip(self.up_samp, self.ups, reversed(skips)):
            h = up(h)
            # align sizes that are not divisible by 2
            if h.shape[2:] != skip.shape[2:]:
                h = F.interpolate(h, size=skip.shape[2:], mode="trilinear",
                                  align_corners=False)
            h = blk(torch.cat([h, skip], dim=1))
        return self.out_proj(h)
