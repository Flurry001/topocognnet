"""Voxel baselines mapping a BPA volume (1, 48, 64, 64) to occupancy logits under one protocol.

unet3d (3D U-Net, MONAI), swinunetr (Swin UNETR, MONAI; z padded 48 -> 64 and cropped back) and
transunet3d (compact 3D TransUNet re-implementation). Metrics are always on the native 48x64x64 grid.
"""
from __future__ import annotations


import torch
import torch.nn as nn

PAD64 = {"swinunetr"}                     # need sides divisible by 32


class _ConvBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.InstanceNorm3d(cout, affine=True), nn.GELU(),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False),
            nn.InstanceNorm3d(cout, affine=True), nn.GELU())

    def forward(self, x):
        return self.net(x)


class TransUNet3D(nn.Module):
    """3D TransUNet: three CNN downsamplings, ViT bottleneck on (6,8,8) = 384 tokens, skip decoder."""

    def __init__(self, width=32, depth=4, heads=8):
        super().__init__()
        w = width
        self.enc0 = _ConvBlock(1, w)
        self.enc1 = _ConvBlock(w, w * 2, stride=2)        # 24x32x32
        self.enc2 = _ConvBlock(w * 2, w * 4, stride=2)    # 12x16x16
        self.enc3 = _ConvBlock(w * 4, w * 8, stride=2)    # 6x8x8
        d = w * 8
        self.pos = nn.Parameter(torch.zeros(1, 6 * 8 * 8, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, d * 2, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.vit = nn.TransformerEncoder(layer, depth)
        self.up3 = nn.ConvTranspose3d(d, w * 4, 2, 2)
        self.dec3 = _ConvBlock(w * 8, w * 4)
        self.up2 = nn.ConvTranspose3d(w * 4, w * 2, 2, 2)
        self.dec2 = _ConvBlock(w * 4, w * 2)
        self.up1 = nn.ConvTranspose3d(w * 2, w, 2, 2)
        self.dec1 = _ConvBlock(w * 2, w)
        self.head = nn.Conv3d(w, 1, 1)

    def forward(self, x):
        s0 = self.enc0(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        b = self.enc3(s2)
        B, C, Z, Y, X = b.shape
        t = b.flatten(2).transpose(1, 2) + self.pos
        t = self.vit(t).transpose(1, 2).reshape(B, C, Z, Y, X)
        d3 = self.dec3(torch.cat([self.up3(t), s2], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), s1], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), s0], 1))
        return self.head(d1)


def build(arch: str) -> nn.Module:
    if arch == "unet3d":
        from monai.networks.nets import UNet
        return UNet(spatial_dims=3, in_channels=1, out_channels=1,
                    channels=(32, 64, 128, 256), strides=(2, 2, 2),
                    num_res_units=2)
    if arch == "swinunetr":
        from monai.networks.nets import SwinUNETR
        return SwinUNETR(in_channels=1, out_channels=1, feature_size=24,
                         spatial_dims=3)
    if arch == "transunet3d":
        return TransUNet3D()
    if arch == "invnet3d":
        # 3DInvNet outputs probabilities; wrap it as logits. Use --input cscan to match
        # the original paper, which takes the time-domain C-scan rather than BPA.
        from topocognnet.baselines.invnet3d.model import InvNet3D

        class _Logit(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = InvNet3D()

            def forward(self, x):
                p = self.net(x).clamp(1e-6, 1 - 1e-6)
                return torch.log(p) - torch.log1p(-p)
        return _Logit()
    raise KeyError(arch)


def pad64(x: torch.Tensor) -> torch.Tensor:
    """(B,1,48,64,64) -> (B,1,64,64,64), zero-padded above the surface (air side)."""
    return nn.functional.pad(x, (0, 0, 0, 0, 16, 0))


def crop48(y: torch.Tensor) -> torch.Tensor:
    return y[:, :, 16:, :, :]
