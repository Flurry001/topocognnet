"""Centerline metrics: hard clDice (same as losses.cldice.hard_cldice) and voxel Dice / IoU."""
from __future__ import annotations

import numpy as np
import torch

from ..losses.cldice import hard_cldice


def voxel_dice(pred_bin: np.ndarray, target_bin: np.ndarray, eps: float = 1e-6) -> float:
    p = pred_bin.astype(bool)
    t = target_bin.astype(bool)
    inter = float((p & t).sum())
    return float((2 * inter + eps) / (p.sum() + t.sum() + eps))


def voxel_iou(pred_bin: np.ndarray, target_bin: np.ndarray, eps: float = 1e-6) -> float:
    p = pred_bin.astype(bool)
    t = target_bin.astype(bool)
    inter = float((p & t).sum())
    return float((inter + eps) / ((p | t).sum() + eps))


def cldice_metric(pred_bin: np.ndarray, target_bin: np.ndarray,
                  iters: int = 10) -> float:
    # hard_cldice expects [B,(1,)D,H,W]; lift the 3D input to [1,1,D,H,W]
    p = torch.from_numpy(pred_bin.astype(np.float32))[None, None]
    t = torch.from_numpy(target_bin.astype(np.float32))[None, None]
    return hard_cldice(p, t, iters=iters)
