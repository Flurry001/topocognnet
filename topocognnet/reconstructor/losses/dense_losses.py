"""Dense per-head losses of the Patch Reconstructor; all return scalar tensors.

Inputs are raw model outputs (no activation); ground truth comes from rasterize.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ground-truth shapes (batch dim omitted):
#   S_gt   int   [D,H,W]     class id
#   L_gt   f32   [D,H,W]     heatmap in [0,1]
#   skel   bool  [D,H,W]     centerline mask
#   R_gt   f32   [D,H,W]     radius in meters on skel, 0 elsewhere
#   T_gt   f32   [3,D,H,W]   unit tangent on skel, 0 elsewhere
#   J_gt   f32   [D,H,W]     heatmap in [0,1]
#   Jt_gt  int   [D,H,W]     node type id on node voxels, -1 elsewhere
#   M_gt   int   [D,H,W]     material id, 0 = unknown


def dice_loss_multiclass(logits: torch.Tensor, target: torch.Tensor,
                         eps: float = 1e-6, ignore_index: int | None = None,
                         weight: torch.Tensor | None = None) -> torch.Tensor:
    """Generalized soft Dice; logits [B,C,D,H,W], target [B,D,H,W] class ids."""
    # weight: optional per-voxel weights [B,1,D,H,W] >= 1 (see data/weak_weight.py),
    # so the weighted Dice stays in [0,1]
    n_cls = logits.shape[1]
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(target.clamp_min(0), num_classes=n_cls).permute(0, 4, 1, 2, 3).float()
    valid = torch.ones_like(target, dtype=torch.bool)
    if ignore_index is not None:
        valid = target != ignore_index
    v = valid.unsqueeze(1).float()
    if weight is not None:
        v = v * weight.to(v.dtype)
    num = (2.0 * probs * one_hot * v).sum(dim=(0, 2, 3, 4))
    den = ((probs + one_hot) * v).sum(dim=(0, 2, 3, 4))
    dice = (num + eps) / (den + eps)
    return 1.0 - dice.mean()


def seg_loss_S(logits: torch.Tensor, S_gt: torch.Tensor,
               class_weights: torch.Tensor | None = None,
               voxel_weight: torch.Tensor | None = None) -> torch.Tensor:
    """Semantic segmentation loss: cross-entropy plus Dice, optionally voxel-weighted."""
    if voxel_weight is None:
        ce = F.cross_entropy(logits, S_gt.long(),
                             weight=class_weights, reduction="mean")
        dl = dice_loss_multiclass(logits, S_gt.long())
        return ce + dl
    # Reduce in fp32: under autocast w.sum() over 8x48x64x64 reaches ~1.5e6, above the
    # fp16 maximum 65504, which would turn ce into 0.
    w = voxel_weight.float()
    ce_map = F.cross_entropy(logits, S_gt.long(),
                             weight=class_weights, reduction="none")
    ce = (ce_map.float() * w.squeeze(1)).sum() / w.sum().clamp_min(1e-6)
    dl = dice_loss_multiclass(logits, S_gt.long(), weight=w)
    return ce + dl


def heatmap_loss(logits: torch.Tensor, target: torch.Tensor,
                 use_focal: bool = True, gamma: float = 2.0,
                 alpha: float = 0.5, eps: float = 1e-6,
                 voxel_weight: torch.Tensor | None = None) -> torch.Tensor:
    """Focal BCE-with-logits plus soft Dice on a [0,1] heatmap, optionally voxel-weighted."""
    target = target.float()
    if target.ndim == logits.ndim - 1:
        target = target.unsqueeze(1)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if use_focal:
        p = torch.sigmoid(logits)
        pt = torch.where(target > 0.5, p, 1 - p)
        bce = (alpha * (1 - pt).pow(gamma) * bce)
    if voxel_weight is None:
        bce = bce.mean()
        p = torch.sigmoid(logits)
        num = (2 * p * target).sum() + eps
        den = (p + target).sum() + eps
    else:
        w = voxel_weight.float()               # reduce in fp32, as above
        bce = (bce.float() * w).sum() / w.sum().clamp_min(1e-6)
        p = torch.sigmoid(logits).float()
        num = (2 * w * p * target).sum() + eps
        den = (w * (p + target)).sum() + eps
    dice = 1.0 - num / den
    return bce + dice


def radius_loss(raw: torch.Tensor, R_gt: torch.Tensor, skel: torch.Tensor,
                eps: float = 1e-6) -> torch.Tensor:
    """SmoothL1 between softplus(raw) and R_gt on skeleton voxels."""
    pred = F.softplus(raw)
    if R_gt.ndim == raw.ndim - 1:
        R_gt = R_gt.unsqueeze(1)
    if skel.ndim == raw.ndim - 1:
        skel = skel.unsqueeze(1)
    mask = skel.float()
    n = mask.sum().clamp_min(1.0)
    return (F.smooth_l1_loss(pred, R_gt, beta=0.01, reduction="none") * mask).sum() / n


def tangent_loss(raw: torch.Tensor, T_gt: torch.Tensor, skel: torch.Tensor,
                 eps: float = 1e-6) -> torch.Tensor:
    """1 - |cos| angle loss on skeleton voxels, symmetric in direction; raw is [B,3,D,H,W]."""
    if skel.ndim == raw.ndim - 1:
        skel = skel.unsqueeze(1)
    pred = raw / raw.norm(dim=1, keepdim=True).clamp_min(eps)
    cos = (pred * T_gt).sum(dim=1, keepdim=True)              # [B,1,D,H,W]
    loss = 1.0 - cos.abs()
    mask = skel.float()
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def _shift_fwd(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Move t[i-1] to position i along dim, zero-filling the first slice."""
    out = torch.zeros_like(t)
    dst = [slice(None)] * t.ndim; dst[dim] = slice(1, None)
    src = [slice(None)] * t.ndim; src[dim] = slice(0, -1)
    out[tuple(dst)] = t[tuple(src)]
    return out


def tangent_smoothness_loss(raw: torch.Tensor, T_gt: torch.Tensor,
                            skel: torch.Tensor) -> torch.Tensor:
    """Penalize bending of the predicted tangent beyond that of the ground truth."""
    # bend = 1 - |cos(T_i, T_{i-1})| over neighbor pairs with both voxels on the skeleton;
    # relu(bend_pred - bend_gt) penalizes zigzags on straight pipes but not real bends
    if skel.ndim == raw.ndim - 1:
        skel = skel.unsqueeze(1)
    pred = raw / raw.norm(dim=1, keepdim=True).clamp_min(1e-6)
    skelf = skel.float()
    total = pred.new_zeros(())
    valid_total = pred.new_zeros(())
    for dim in (2, 3, 4):                          # z, y, x neighbors
        Tn_p = _shift_fwd(pred, dim)
        Tn_g = _shift_fwd(T_gt, dim)
        skn = _shift_fwd(skelf, dim)
        valid = skelf * skn                        # [B,1,D,H,W]
        cp = 1.0 - (pred * Tn_p).sum(dim=1, keepdim=True).abs()
        cg = 1.0 - (T_gt * Tn_g).sum(dim=1, keepdim=True).abs()
        total = total + ((cp - cg).clamp_min(0.0) * valid).sum()
        valid_total = valid_total + valid.sum()
    return total / valid_total.clamp_min(1.0)


def nodetype_loss(logits: torch.Tensor, Jt_gt: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on node voxels (Jt_gt >= 0); 0 when the batch has none, avoiding NaN."""
    if (Jt_gt >= 0).sum() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits, Jt_gt.long(), ignore_index=-1, reduction="mean")


def material_loss(logits: torch.Tensor, M_gt: torch.Tensor) -> torch.Tensor:
    """Cross-entropy; class 0 (unknown) is treated as a regular class."""
    return F.cross_entropy(logits, M_gt.long(), reduction="mean")
