"""Skeleton Recall loss (Kirchhoff et al., ECCV 2024, arXiv:2404.03010).

One minus the soft recall of the predicted foreground on the dilated ground-truth skeleton;
it penalizes missed coverage (fragmentation) without soft skeletonization.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def tube(skel: torch.Tensor, radius: int = 1) -> torch.Tensor:
    """Dilate a binary skeleton [B,1,D,H,W] into a tube by max-pooling."""
    k = 2 * radius + 1
    return F.max_pool3d(skel, kernel_size=k, stride=1, padding=radius)


def skeleton_recall_loss(prob: torch.Tensor, skel: torch.Tensor, *, radius: int = 1,
                         eps: float = 1.0) -> torch.Tensor:
    """1 - soft recall of prob [B,1,D,H,W] on the tubed skeleton; eps gives empty patches loss 0."""
    t = tube(skel.float(), radius)
    num = (prob * t).sum(dim=(1, 2, 3, 4))
    den = t.sum(dim=(1, 2, 3, 4))
    return (1.0 - (num + eps) / (den + eps)).mean()
