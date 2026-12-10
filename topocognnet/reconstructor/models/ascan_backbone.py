"""End-to-end A-scan to voxel front end; the network learns the migration (no BPA needed).

Input (B, 1, 16, 16, 417) A-scans, output (B, feat_dim, 48, 64, 64) voxel features.
Axes: A-scan (ant_y, ant_x, t) -> voxel (Z=depth, Y=ant_y, X=ant_x), as in dense/labels.npz.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tubular_blocks import _ResBlock


class AScanVoxelBackbone(nn.Module):
    def __init__(self, in_channels: int = 1, feat_dim: int = 32,
                 target_shape: tuple[int, int, int] = (48, 64, 64),
                 n_time: int = 417, grid: tuple[int, int] = (16, 16),
                 t_ch: int = 64, base: int = 32, use_bpa: bool = False):
        super().__init__()
        self.target_shape = target_shape
        self.grid = grid
        self.use_bpa = use_bpa
        D, H, W = target_shape

        # time to depth: 1D convolutions per antenna, pooled to D depth bins
        self.time = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, stride=2, padding=3),
            nn.GroupNorm(8, 32), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv1d(32, 64, 7, stride=2, padding=3),
            nn.GroupNorm(8, 64), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv1d(64, t_ch, 5, stride=1, padding=2),
            nn.GroupNorm(8, t_ch), nn.LeakyReLU(0.1, inplace=True),
        )
        self.depth_pool = nn.AdaptiveAvgPool1d(D)

        # voxel refinement with oriented convolutions; an optional 1-channel BPA image
        # is concatenated as a geometric prior
        self.enc0 = _ResBlock(t_ch + (1 if use_bpa else 0), base)
        self.down = nn.Conv3d(base, base, 2, stride=2)
        self.enc1 = _ResBlock(base, 2 * base)
        self.up = nn.ConvTranspose3d(2 * base, base, 2, stride=2)
        self.dec0 = _ResBlock(2 * base, base)
        self.out_proj = nn.Conv3d(base, feat_dim, 1)
        self.bottleneck: torch.Tensor | None = None
        self.bottleneck_ch = 2 * base

    def forward(self, x: torch.Tensor, bpa: torch.Tensor | None = None
                ) -> torch.Tensor:
        # x: (B, C_in, ant_y, ant_x, T)
        B, Cin, gy, gx, T = x.shape
        D, H, W = self.target_shape
        xt = x.permute(0, 2, 3, 1, 4).reshape(B * gy * gx, Cin, T)   # (B*256, C, T)
        h = self.time(xt)                                            # (B*256, t_ch, T')
        h = self.depth_pool(h)                                       # (B*256, t_ch, D)
        t_ch = h.shape[1]
        h = h.reshape(B, gy, gx, t_ch, D).permute(0, 3, 4, 1, 2)     # (B, t_ch, D, gy, gx)
        # aperture 16x16 -> H x W
        h = F.interpolate(h, size=(D, H, W), mode="trilinear", align_corners=False)
        if self.use_bpa and bpa is not None:
            if bpa.shape[2:] != (D, H, W):
                bpa = F.interpolate(bpa, size=(D, H, W), mode="trilinear",
                                    align_corners=False)
            h = torch.cat([h, bpa], dim=1)
        e0 = self.enc0(h)
        e1 = self.enc1(self.down(e0))
        self.bottleneck = e1
        u = self.up(e1)
        if u.shape[2:] != e0.shape[2:]:
            u = F.interpolate(u, size=e0.shape[2:], mode="trilinear",
                              align_corners=False)
        d0 = self.dec0(torch.cat([u, e0], dim=1))
        return self.out_proj(d0)


class ApertureMigration(nn.Module):
    """Learned migration: attention over the antenna grid per depth bin, then 4x upsampling."""

    def __init__(self, ch: int, out_ch: int, grid=(16, 16), n_heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        gy, gx = grid
        self.grid = grid
        self.pos = nn.Parameter(torch.zeros(1, gy * gx, ch))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=ch, nhead=n_heads, dim_feedforward=2 * ch,
            dropout=dropout, batch_first=True, norm_first=True)
        self.attn = nn.TransformerEncoder(layer, num_layers=2)
        # learned upsampling 16 -> 32 -> 64; depth unchanged
        self.up = nn.Sequential(
            nn.ConvTranspose3d(ch, out_ch, (1, 2, 2), stride=(1, 2, 2)),
            nn.GroupNorm(min(8, out_ch), out_ch), nn.LeakyReLU(0.1, inplace=True),
            nn.ConvTranspose3d(out_ch, out_ch, (1, 2, 2), stride=(1, 2, 2)),
            nn.GroupNorm(min(8, out_ch), out_ch), nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, C, D, gy, gx)
        B, C, D, gy, gx = h.shape
        t = h.permute(0, 2, 3, 4, 1).reshape(B * D, gy * gx, C)   # (B*D, 256, C)
        t = self.attn(t + self.pos)
        t = t.reshape(B, D, gy, gx, C).permute(0, 4, 1, 2, 3)     # (B, C, D, gy, gx)
        return self.up(t)                                          # (B, out_ch, D, 64, 64)


class AScanVoxelBackboneV2(nn.Module):
    """Larger front end: deeper time encoder, learned migration, 3-level oriented-conv U-Net."""

    def __init__(self, in_channels: int = 1, feat_dim: int = 32,
                 target_shape: tuple[int, int, int] = (48, 64, 64),
                 n_time: int = 417, grid: tuple[int, int] = (16, 16),
                 t_ch: int = 96, base: int = 48, use_bpa: bool = False, k: int = 5,
                 dropout: float = 0.1):
        super().__init__()
        self.target_shape = target_shape
        self.grid = grid
        self.use_bpa = use_bpa
        D, H, W = target_shape

        self.time = nn.Sequential(
            nn.Conv1d(in_channels, 48, 7, stride=2, padding=3),
            nn.GroupNorm(8, 48), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv1d(48, 96, 7, stride=2, padding=3),
            nn.GroupNorm(8, 96), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv1d(96, t_ch, 5, stride=2, padding=2),
            nn.GroupNorm(8, t_ch), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv1d(t_ch, t_ch, 3, stride=1, padding=1),
            nn.GroupNorm(8, t_ch), nn.LeakyReLU(0.1, inplace=True),
        )
        self.depth_pool = nn.AdaptiveAvgPool1d(D)
        self.migration = ApertureMigration(t_ch, base, grid=grid, dropout=dropout)

        in_ref = base + (1 if use_bpa else 0)
        self.stem = _ResBlock(in_ref, base, k)
        self.d1p = nn.Conv3d(base, base, 2, stride=2)
        self.e1 = _ResBlock(base, 2 * base, k)
        self.d2p = nn.Conv3d(2 * base, 2 * base, 2, stride=2)
        self.e2 = _ResBlock(2 * base, 4 * base, k)
        self.u2 = nn.ConvTranspose3d(4 * base, 2 * base, 2, stride=2)
        self.dec2 = _ResBlock(4 * base, 2 * base, k)
        self.u1 = nn.ConvTranspose3d(2 * base, base, 2, stride=2)
        self.dec1 = _ResBlock(2 * base, base, k)
        self.out_proj = nn.Conv3d(base, feat_dim, 1)
        self.bottleneck: torch.Tensor | None = None
        self.bottleneck_ch = 4 * base

    def forward(self, x: torch.Tensor, bpa: torch.Tensor | None = None
                ) -> torch.Tensor:
        B, Cin, gy, gx, T = x.shape
        D, H, W = self.target_shape
        xt = x.permute(0, 2, 3, 1, 4).reshape(B * gy * gx, Cin, T)
        h = self.depth_pool(self.time(xt))                       # (B*256, t_ch, D)
        h = h.reshape(B, gy, gx, h.shape[1], D).permute(0, 3, 4, 1, 2)  # (B,t_ch,D,gy,gx)
        h = self.migration(h)                                    # (B, base, D, H, W)
        if self.use_bpa and bpa is not None:
            if bpa.shape[2:] != (D, H, W):
                bpa = F.interpolate(bpa, size=(D, H, W), mode="trilinear",
                                    align_corners=False)
            h = torch.cat([h, bpa], dim=1)
        s = self.stem(h)
        e1 = self.e1(self.d1p(s))
        e2 = self.e2(self.d2p(e1))
        self.bottleneck = e2
        u = self.dec2(torch.cat([self._match(self.u2(e2), e1), e1], dim=1))
        u = self.dec1(torch.cat([self._match(self.u1(u), s), s], dim=1))
        return self.out_proj(u)

    @staticmethod
    def _match(a: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if a.shape[2:] != ref.shape[2:]:
            a = F.interpolate(a, size=ref.shape[2:], mode="trilinear",
                              align_corners=False)
        return a
