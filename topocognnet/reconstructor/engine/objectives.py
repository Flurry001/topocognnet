"""Loss terms of the Patch Reconstructor and the batch collation used by the trainer."""
from __future__ import annotations

import numpy as np
import torch

from ..losses.cldice import soft_cldice
from ..losses.skeleton_recall import skeleton_recall_loss
from ..losses.dense_losses import (
    heatmap_loss, material_loss, nodetype_loss, radius_loss, seg_loss_S,
    tangent_loss, tangent_smoothness_loss,
)
from ..losses.embedding import embedding_loss
from ..losses.topo_ph import betti_loss
from ..losses.betti_matching import betti_matching_loss


TASK_NAMES = ["S", "L", "R", "T", "Tsm", "E", "J", "Jt", "M", "A", "gneg",
              "cldice", "srec", "ph", "bm"]


def _to_tensor(x):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x)
    return x


def collate_dict(batch: list[dict]) -> dict:
    out: dict = {}
    keys = set().union(*(b.keys() for b in batch))
    for k in keys:
        vals = [b.get(k) for b in batch if k in b]
        if not vals:
            continue
        if k == "meta":
            out["meta"] = vals
            continue
        ts = [_to_tensor(v) for v in vals]
        if all(isinstance(t, torch.Tensor) for t in ts):
            out[k] = torch.stack(ts, dim=0)
        else:
            out[k] = ts
    return out


def compute_losses(out: dict[str, torch.Tensor],
                   batch: dict[str, torch.Tensor],
                   pipe_class_idx: int,
                   *, ph_enabled: bool = False,
                   bm_enabled: bool = False,
                   topo_mode: str = "cldice",
                   ghost_neg: bool = False,
                   weak_heads: str = "") -> dict[str, torch.Tensor]:
    """One loss per task; the aggregator weights them.

    weak_heads lists the heads ("S", "L") that use the per-voxel weight batch["w_gt"] [B,D,H,W]
    (see data/weak_weight.py); "" means unweighted.
    """
    losses: dict[str, torch.Tensor] = {}
    w_vox = None
    if weak_heads and "w_gt" in batch:
        w_vox = batch["w_gt"].float()
        if w_vox.ndim == 4:
            w_vox = w_vox.unsqueeze(1)               # [B,1,D,H,W]

    if "S" in out:
        losses["S"] = seg_loss_S(
            out["S"], batch["S_gt"],
            voxel_weight=(w_vox if (w_vox is not None and "S" in weak_heads) else None))
    if "L" in out:
        L_gt = batch["L_gt"].unsqueeze(1).float()
        losses["L"] = heatmap_loss(
            out["L"], L_gt,
            voxel_weight=(w_vox if (w_vox is not None and "L" in weak_heads) else None))
    if "R" in out:
        losses["R"] = radius_loss(out["R"], batch["R_gt"].unsqueeze(1).float(),
                                   batch["skel"].unsqueeze(1).bool())
    if "T" in out:
        losses["T"] = tangent_loss(out["T"], batch["T_gt"].float(),
                                    batch["skel"].unsqueeze(1).bool())
        losses["Tsm"] = tangent_smoothness_loss(
            out["T"], batch["T_gt"].float(), batch["skel"].unsqueeze(1).bool())
    if "E" in out and "inst_gt" in batch:
        losses["E"] = embedding_loss(out["E"], batch["inst_gt"].long())
    if "J" in out:
        J_gt = batch["J_gt"].unsqueeze(1).float()
        losses["J"] = heatmap_loss(out["J"], J_gt)
    if "Jt" in out:
        losses["Jt"] = nodetype_loss(out["Jt"], batch["Jt_gt"])
    if "M" in out:
        losses["M"] = material_loss(out["M"], batch["M_gt"])
    # Amplitude head: regress the per-sample normalized BPA envelope so the shared features
    # keep the amplitude ranking (weak echoes and ghosts stay low).
    if "A" in out and "bpa_gt" in batch:
        bpa_gt = batch["bpa_gt"].float()
        valid = bpa_gt.amax(dim=(1, 2, 3, 4)) > 0        # all zero = no BPA for this sample
        if valid.any():
            losses["A"] = torch.nn.functional.smooth_l1_loss(
                torch.sigmoid(out["A"][valid]), bpa_gt[valid])

    # Amplitude-weighted negatives: strong echoes on background voxels (multiples, sidelobes,
    # clutter) penalize the pipe probability. Pipe voxels are masked out, so recall is unaffected.
    if ghost_neg and "S" in out and "bpa_gt" in batch:
        p_pipe = torch.softmax(out["S"], dim=1)[:, pipe_class_idx]
        bg = (batch["S_gt"] != pipe_class_idx).float()
        w = batch["bpa_gt"].float().squeeze(1) * bg
        losses["gneg"] = (w * p_pipe).sum() / w.sum().clamp_min(1.0)

    # connectivity loss: soft-clDice, or Skeleton Recall (ECCV'24) on the GT skeleton from the labels
    if "S" in out and topo_mode in ("cldice", "both"):
        p_pipe = torch.softmax(out["S"], dim=1)[:, pipe_class_idx:pipe_class_idx + 1]
        target_pipe = (batch["S_gt"] == pipe_class_idx).float().unsqueeze(1)
        losses["cldice"] = soft_cldice(p_pipe, target_pipe, iters=8)
    if "S" in out and topo_mode in ("skelrecall", "both") and "skel" in batch:
        p_pipe = torch.softmax(out["S"], dim=1)[:, pipe_class_idx:pipe_class_idx + 1]
        losses["srec"] = skeleton_recall_loss(p_pipe, batch["skel"].unsqueeze(1).float())

    # persistent-homology Betti loss (slow; --ph-weight > 0, after the warmup)
    if ph_enabled and "S" in out:
        p_pipe = torch.softmax(out["S"], dim=1)[:, pipe_class_idx]      # [B, D, H, W]
        # fixed target: one component, no loops
        losses["ph"] = betti_loss(p_pipe, beta0_target=1, beta1_target=0)

    # Betti matching: spatially matched topological features (false crossings, missing loops)
    if bm_enabled and "S" in out:
        p_pipe = torch.softmax(out["S"], dim=1)[:, pipe_class_idx]      # [B, D, H, W]
        target_pipe = (batch["S_gt"] == pipe_class_idx).float()
        losses["bm"] = betti_matching_loss(p_pipe, target_pipe)

    return losses
