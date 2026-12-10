"""Soft-clDice loss (Shit et al., CVPR 2021) with min/max-pool soft skeletons.

Inputs are probabilities in [0,1], shape [B, 1, D, H, W] or [B, D, H, W].
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _ensure_5d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:                      # [B, D, H, W] -> [B, 1, D, H, W]
        return x.unsqueeze(1)
    if x.ndim != 5:
        raise ValueError(f"need [B,(1,)D,H,W], got {x.shape}")
    return x


def soft_erode(x: torch.Tensor) -> torch.Tensor:
    """3D erosion as a min-pool."""
    return -F.max_pool3d(-x, kernel_size=3, stride=1, padding=1)


def soft_dilate(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool3d(x, kernel_size=3, stride=1, padding=1)


def soft_open(x: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(x))


def soft_skel(x: torch.Tensor, iters: int = 10) -> torch.Tensor:
    """Iterative soft skeleton (clDice paper, Eq. 4)."""
    x = _ensure_5d(x)
    s = x - soft_open(x)
    for _ in range(iters):
        x = soft_erode(x)
        s = s + F.relu(x - soft_open(x) - s)
    return s.clamp(0.0, 1.0)


def soft_cldice(pred: torch.Tensor, target: torch.Tensor,
                iters: int = 10, eps: float = 1e-6) -> torch.Tensor:
    """Scalar clDice loss: 1 - harmonic mean of topology precision and sensitivity."""
    pred = _ensure_5d(pred)
    target = _ensure_5d(target).float()
    sp = soft_skel(pred, iters=iters)
    st = soft_skel(target, iters=iters)
    tprec = (sp * target).sum() / (sp.sum() + eps)       # topology precision
    tsens = (st * pred).sum()   / (st.sum() + eps)       # topology sensitivity
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens + eps)


# clDice metric on binary inputs (evaluation only).
@torch.no_grad()
def hard_cldice(pred_bin: torch.Tensor, target_bin: torch.Tensor,
                iters: int = 10, eps: float = 1e-6) -> float:
    pred_bin = _ensure_5d(pred_bin).float()
    target_bin = _ensure_5d(target_bin).float()
    sp = soft_skel(pred_bin, iters=iters)
    st = soft_skel(target_bin, iters=iters)
    tprec = (sp * target_bin).sum() / (sp.sum() + eps)
    tsens = (st * pred_bin).sum()   / (st.sum() + eps)
    return float(2.0 * tprec * tsens / (tprec + tsens + eps))
