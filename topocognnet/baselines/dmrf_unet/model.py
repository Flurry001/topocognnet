"""PyTorch port of DMRF-UNet (official 2D TF/Keras code: github.com/qiqi-dai/DMRF-UNet).

MRF blocks follow the official code. Adaptations: single stage (no clutter-free intermediate GT),
f0=32, input one B-scan row resized to 128x128, output that row's z-x occupancy slice (48, 64).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _c(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2), nn.ReLU(True))


class MultiScale(nn.Module):
    def __init__(self, cin, f):
        super().__init__()
        self.b1 = _c(cin, f, 1)
        self.b3 = _c(cin, f)
        self.b5 = nn.Sequential(_c(cin, f), _c(f, f))
        self.b7 = nn.Sequential(_c(cin, f), _c(f, f), _c(f, f))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b3(x), self.b5(x), self.b7(x)], 1)


class MRFBlock(nn.Module):
    """multi_scale -> conv3 -> multi_scale -> conv3, shared by down, bottleneck and up blocks."""

    def __init__(self, cin, f):
        super().__init__()
        q = f // 4
        self.m1 = MultiScale(cin, q)
        self.c1 = _c(q * 4, f)
        self.m2 = MultiScale(f, q)
        self.c2 = _c(q * 4, f)

    def forward(self, x):
        return self.c2(self.m2(self.c1(self.m1(x))))


class DMRFUNet2D(nn.Module):
    def __init__(self, f0=32, out_hw=(48, 64)):
        super().__init__()
        f = [f0, f0 * 2, f0 * 4, f0 * 8, f0 * 16]
        self.out_hw = out_hw
        self.d1, self.d2 = MRFBlock(1, f[0]), MRFBlock(f[0], f[1])
        self.d3, self.d4 = MRFBlock(f[1], f[2]), MRFBlock(f[2], f[3])
        self.bn = MRFBlock(f[3], f[4])
        self.pool = nn.MaxPool2d(2)
        # the official up-conv is Keras k=2 'same'; k=3 keeps sizes exact in PyTorch
        self.uc = nn.ModuleList([_c(f[4], f[3]), _c(f[3], f[2]),
                                 _c(f[2], f[1]), _c(f[1], f[0])])
        self.u1, self.u2 = MRFBlock(f[3] * 2, f[3]), MRFBlock(f[2] * 2, f[2])
        self.u3, self.u4 = MRFBlock(f[1] * 2, f[1]), MRFBlock(f[0] * 2, f[0])
        self.head = nn.Conv2d(f[0], 1, 1)

    def forward(self, x):                     # (B,1,128,128)
        c1 = self.d1(x)
        c2 = self.d2(self.pool(c1))
        c3 = self.d3(self.pool(c2))
        c4 = self.d4(self.pool(c3))
        b = self.bn(self.pool(c4))
        up = lambda t, conv: conv(F.interpolate(t, scale_factor=2, mode="nearest"))
        u = self.u1(torch.cat([up(b, self.uc[0]), c4], 1))
        u = self.u2(torch.cat([up(u, self.uc[1]), c3], 1))
        u = self.u3(torch.cat([up(u, self.uc[2]), c2], 1))
        u = self.u4(torch.cat([up(u, self.uc[3]), c1], 1))
        out = self.head(u)                    # (B,1,128,128) logits
        return F.interpolate(out, size=self.out_hw, mode="bilinear",
                             align_corners=False)
