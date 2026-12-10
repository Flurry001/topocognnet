"""2D U-Net for BEV maps with row/column strip pooling at the bottleneck (SPNet style).

Strip pooling gives every pixel whole-row and whole-column context, which lets it join collinear
pipe fragments that are metres apart and out of reach of plain convolutions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Blk(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.InstanceNorm2d(cout, affine=True), nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.InstanceNorm2d(cout, affine=True), nn.GELU())

    def forward(self, x):
        return self.net(x)


class StripPool(nn.Module):
    """Row and column strip pooling, 1x1 fusion, residual add."""

    def __init__(self, c):
        super().__init__()
        self.row = nn.Conv2d(c, c // 2, (1, 3), padding=(0, 1), bias=False)
        self.col = nn.Conv2d(c, c // 2, (3, 1), padding=(1, 0), bias=False)
        self.fuse = nn.Sequential(nn.InstanceNorm2d(c, affine=True), nn.GELU(),
                                  nn.Conv2d(c, c, 1))

    def forward(self, x):
        B, C, H, W = x.shape
        r = self.row(F.adaptive_avg_pool2d(x, (H, 1)).expand(-1, -1, H, W))
        c = self.col(self.colin(x) if False else F.adaptive_avg_pool2d(x, (1, W)).expand(-1, -1, H, W))
        c = self.col(F.adaptive_avg_pool2d(x, (1, W)).expand(-1, -1, H, W)) if False else c
        return x + self.fuse(torch.cat([r, c], 1))


class BevUNet(nn.Module):
    def __init__(self, in_ch, out_ch, base=32):
        super().__init__()
        cs = [base, base * 2, base * 4, base * 8, base * 16]
        self.e0 = _Blk(in_ch, cs[0])
        self.e1 = _Blk(cs[0], cs[1]); self.e2 = _Blk(cs[1], cs[2])
        self.e3 = _Blk(cs[2], cs[3]); self.e4 = _Blk(cs[3], cs[4])
        self.pool = nn.MaxPool2d(2)
        self.sp = StripPool(cs[4])
        self.u3 = nn.ConvTranspose2d(cs[4], cs[3], 2, 2); self.d3 = _Blk(cs[3] * 2, cs[3])
        self.u2 = nn.ConvTranspose2d(cs[3], cs[2], 2, 2); self.d2 = _Blk(cs[2] * 2, cs[2])
        self.u1 = nn.ConvTranspose2d(cs[2], cs[1], 2, 2); self.d1 = _Blk(cs[1] * 2, cs[1])
        self.u0 = nn.ConvTranspose2d(cs[1], cs[0], 2, 2); self.d0 = _Blk(cs[0] * 2, cs[0])
        self.head = nn.Conv2d(cs[0], out_ch, 1)

    def forward(self, x):
        s0 = self.e0(x)
        s1 = self.e1(self.pool(s0)); s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2)); b = self.sp(self.e4(self.pool(s3)))
        d = self.d3(torch.cat([self.u3(b), s3], 1))
        d = self.d2(torch.cat([self.u2(d), s2], 1))
        d = self.d1(torch.cat([self.u1(d), s1], 1))
        d = self.d0(torch.cat([self.u0(d), s0], 1))
        return self.head(d)
