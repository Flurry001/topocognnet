"""Shared 3D backbones of the Patch Reconstructor.

Each backbone returns a feature map F: [B, feat_dim, D, H, W] at the input resolution;
the task heads in heads.py project F to the dense fields.
"""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from monai.networks.nets import BasicUNet, SwinUNETR

from .tubular_blocks import TubularUNet
from .ascan_backbone import AScanVoxelBackbone, AScanVoxelBackboneV2


def make_backbone(name: Literal["basic_unet", "swin_unetr", "tubular_unet",
                                "ascan_voxel"], *,
                  in_channels: int, feat_dim: int,
                  spatial_dims: int = 3,
                  features: tuple[int, ...] = (32, 32, 64, 128, 256, 32),
                  img_size: tuple[int, int, int] = (48, 64, 64),
                  use_bpa: bool = False,
                  v2_base: int | None = None,
                  v2_t_ch: int | None = None,
                  v2_k: int | None = None,
                  ) -> nn.Module:
    """Build a backbone by name; all return [B, feat_dim, D, H, W] features."""
    if name == "invnet_topo":
        # PR-Inv: reads only the BPA volume [B, 1, 48, 64, 64]; the A-scan input is ignored.
        # in_channels, v2_*, img_size and features do not apply.
        if not use_bpa:
            raise ValueError("invnet_topo requires use_bpa=True (--use-bpa)")
        from .invnet_topo import InvNetTopoBackbone
        return InvNetTopoBackbone(feat_dim=feat_dim)
    # A-scan input [B, C_in, 16, 16, 417]
    if name == "ascan_voxel":
        return AScanVoxelBackbone(in_channels=in_channels, feat_dim=feat_dim,
                                  target_shape=img_size, use_bpa=use_bpa)
    if name == "coupled_heads":
        # same backbone as ascan_voxel_v2; the separate name keeps checkpoint configs
        # self-describing (the coupled heads live in coupled_heads.py)
        from .coupled_heads import make_coupled_backbone
        return make_coupled_backbone(in_channels=in_channels, feat_dim=feat_dim,
                                       target_shape=img_size, use_bpa=use_bpa,
                                       v2_base=v2_base, v2_t_ch=v2_t_ch, v2_k=v2_k)
    if name == "ascan_voxel_v2":
        kw = {}
        if v2_base is not None:
            kw["base"] = v2_base
        if v2_t_ch is not None:
            kw["t_ch"] = v2_t_ch
        if v2_k is not None:
            kw["k"] = v2_k
        return AScanVoxelBackboneV2(in_channels=in_channels, feat_dim=feat_dim,
                                    target_shape=img_size, use_bpa=use_bpa, **kw)
    # voxel input [B, C_in, D, H, W]
    if name == "tubular_unet":
        # fixed down-sampling widths; the 6-entry MONAI `features` does not apply
        feats = (32, 64, 128, 256)
        return TubularUNet(in_channels=in_channels, feat_dim=feat_dim,
                           features=feats)
    if name == "basic_unet":
        return BasicUNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=feat_dim,
            features=features,
            dropout=0.0,
            act=("LeakyReLU", {"negative_slope": 0.1, "inplace": True}),
        )
    if name == "swin_unetr":
        # needs img_size; sizes that are not multiples of 32 are padded internally
        return SwinUNETR(
            img_size=img_size,
            in_channels=in_channels,
            out_channels=feat_dim,
            feature_size=24,
            spatial_dims=spatial_dims,
        )
    raise ValueError(f"unknown backbone: {name}")
