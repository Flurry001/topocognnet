"""Task heads of the Patch Reconstructor.

Each head maps the shared feature map F: [B, Cf, D, H, W] to one dense field and returns
raw logits; activations are applied by activate() or by the losses.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResConvBlock(nn.Module):
    """3x3x3 residual conv block followed by a 1x1x1 projection to raw outputs."""

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()
        groups = min(8, mid_ch)
        self.conv1 = nn.Conv3d(in_ch, mid_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, mid_ch)
        self.conv2 = nn.Conv3d(mid_ch, mid_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, mid_ch)
        self.skip = nn.Conv3d(in_ch, mid_ch, 1)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.proj = nn.Conv3d(mid_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        h = self.act(h + self.skip(x))
        return self.proj(h)


def _conv_block(in_ch: int, mid_ch: int, out_ch: int) -> nn.Module:
    """Old name kept for compatibility; returns a _ResConvBlock."""
    return _ResConvBlock(in_ch, mid_ch, out_ch)


# Output keys:
#   S  semantic class   [B, C_sem, D, H, W]   softmax
#   L  centerline       [B, 1, D, H, W]       sigmoid
#   R  radius           [B, 1, D, H, W]       softplus
#   T  tangent          [B, 3, D, H, W]       L2-normalized
#   E  strand embedding [B, d_emb, D, H, W]   L2-normalized
#   J  junction         [B, 1, D, H, W]       sigmoid
#   Jt node type        [B, C_node, D, H, W]  softmax
#   M  material         [B, C_mat, D, H, W]   softmax (optional)
#   A  amplitude        [B, 1, D, H, W]       sigmoid (optional)
class TaskHeads(nn.ModuleDict):
    """All task heads, keyed by short name."""

    def __init__(self, feat_dim: int, n_sem: int, n_node: int, n_mat: int,
                 mid_dim: int | None = None,
                 use_material: bool = True,
                 use_embedding: bool = True,
                 embedding_dim: int = 8,
                 use_amplitude: bool = False):
        super().__init__()
        mid_dim = mid_dim or feat_dim
        self["S"]  = _conv_block(feat_dim, mid_dim, n_sem)
        self["L"]  = _conv_block(feat_dim, mid_dim, 1)
        self["R"]  = _conv_block(feat_dim, mid_dim, 1)
        self["T"]  = _conv_block(feat_dim, mid_dim, 3)
        self["J"]  = _conv_block(feat_dim, mid_dim, 1)
        self["Jt"] = _conv_block(feat_dim, mid_dim, n_node)
        if use_material:
            self["M"] = _conv_block(feat_dim, mid_dim, n_mat)
        if use_embedding:
            # per-voxel instance embedding: close within a pipe, far between pipes
            self["E"] = _conv_block(feat_dim, mid_dim, embedding_dim)
        if use_amplitude:
            # regresses the BPA envelope so features keep amplitude; weak echoes
            # (ghosts, clutter) must come out low here
            self["A"] = _conv_block(feat_dim, mid_dim, 1)

    def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        return {k: head(feat) for k, head in self.items()}


def activate(out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Apply the output activations; returns a new dict."""
    a: dict[str, torch.Tensor] = {}
    if "S"  in out: a["S"]  = F.softmax(out["S"], dim=1)
    if "L"  in out: a["L"]  = torch.sigmoid(out["L"])
    if "R"  in out: a["R"]  = F.softplus(out["R"])
    if "T"  in out:
        t = out["T"]
        a["T"] = t / (t.norm(dim=1, keepdim=True).clamp_min(1e-6))
    if "E"  in out:                              # L2-normalized, as in the loss
        e = out["E"]
        a["E"] = e / e.norm(dim=1, keepdim=True).clamp_min(1e-6)
    if "J"  in out: a["J"]  = torch.sigmoid(out["J"])
    if "Jt" in out: a["Jt"] = F.softmax(out["Jt"], dim=1)
    if "M"  in out: a["M"]  = F.softmax(out["M"], dim=1)
    if "A"  in out: a["A"]  = torch.sigmoid(out["A"])
    return a
