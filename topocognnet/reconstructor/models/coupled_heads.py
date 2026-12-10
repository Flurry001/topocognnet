"""Coupled task heads (backbone name "coupled_heads") for the Patch Reconstructor.

A coarse pass predicts S/L/T/J with deep supervision, the activated hypotheses condition a
refinement trunk, and the usual TaskHeads give the final outputs. The backbone is unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ascan_backbone import AScanVoxelBackboneV2
from .heads import TaskHeads, _ResConvBlock
from .tubular_blocks import _ResBlock

# deep-supervision weights: 0.3x those of the main heads (S 1.0, L 1.0, T 0.5, J 1.5)
AUX_TASKS = ["S0", "L0", "T0", "J0"]
AUX_WEIGHTS = {"S0": 0.3, "L0": 0.3, "T0": 0.15, "J0": 0.45}


def make_coupled_backbone(*, in_channels: int, feat_dim: int,
                            target_shape: tuple[int, int, int] = (48, 64, 64),
                            use_bpa: bool = False,
                            v2_base: int | None = None,
                            v2_t_ch: int | None = None,
                            v2_k: int | None = None) -> nn.Module:
    """Same backbone as ascan_voxel_v2; only the heads differ."""
    kw = {}
    if v2_base is not None:
        kw["base"] = v2_base
    if v2_t_ch is not None:
        kw["t_ch"] = v2_t_ch
    if v2_k is not None:
        kw["k"] = v2_k
    return AScanVoxelBackboneV2(in_channels=in_channels, feat_dim=feat_dim,
                                target_shape=target_shape, use_bpa=use_bpa, **kw)


class CoupledTaskHeads(nn.Module):
    """Two-pass heads: coarse hypotheses, a conditioned refinement trunk, then a TaskHeads bank."""

    # mode="full": coarse pass + hypothesis concat + fuse + trunk + bank.
    # mode="trunk": fuse + trunk + bank only (capacity control without conditioning).
    # The bank can be warm-started from plain TaskHeads by remapping heads.* to heads.bank.*.

    def __init__(self, feat_dim, n_sem, n_node, n_mat, mid_dim=None,
                 use_material=True, use_embedding=True, embedding_dim=8,
                 use_amplitude=False, mode="full", refine_k=7, hyp_dropout=0.2):
        super().__init__()
        assert mode in ("trunk", "full")
        self.mode, self.hyp_dropout = mode, hyp_dropout
        n_hyp = n_sem + 5                    # S0 classes + L0 (1) + unit T0 (3) + J0 (1)
        if mode == "full":
            self.coarse = _ResConvBlock(feat_dim, feat_dim, feat_dim)
            self.p_S0 = nn.Conv3d(feat_dim, n_sem, 1)
            self.p_L0 = nn.Conv3d(feat_dim, 1, 1)
            self.p_T0 = nn.Conv3d(feat_dim, 3, 1)
            self.p_J0 = nn.Conv3d(feat_dim, 1, 1)
        in_fuse = feat_dim + (n_hyp if mode == "full" else 0)
        self.fuse = nn.Conv3d(in_fuse, feat_dim, 1)
        self.refine = nn.Sequential(_ResBlock(feat_dim, feat_dim, refine_k),
                                    _ResBlock(feat_dim, feat_dim, refine_k))
        self.bank = TaskHeads(feat_dim, n_sem, n_node, n_mat, mid_dim,
                              use_material, use_embedding, embedding_dim,
                              use_amplitude)

    def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        aux: dict[str, torch.Tensor] = {}
        if self.mode == "full":
            c = self.coarse(feat)
            S0, L0, T0, J0 = self.p_S0(c), self.p_L0(c), self.p_T0(c), self.p_J0(c)
            aux = {"S0": S0, "L0": L0, "T0": T0, "J0": J0}
            # hypothesis activations in fp32 (softmax and normalization degrade in half
            # precision); torch.autocast(enabled=False) also turns off CPU autocast
            dev = "cuda" if feat.is_cuda else "cpu"
            with torch.autocast(device_type=dev, enabled=False):
                t0 = T0.float()
                H = torch.cat([F.softmax(S0.float(), 1), torch.sigmoid(L0.float()),
                               t0 / t0.norm(dim=1, keepdim=True).clamp_min(1e-3),
                               torch.sigmoid(J0.float())], dim=1)
            H = H.to(feat.dtype)
            if self.training and self.hyp_dropout > 0:                  # per-sample dropout
                keep = (torch.rand(H.shape[0], 1, 1, 1, 1, device=H.device)
                        >= self.hyp_dropout).to(H.dtype)
                H = H * keep
            feat = torch.cat([feat, H], dim=1)
        out = self.bank(self.refine(self.fuse(feat)))
        out.update(aux)                                 # activate() ignores the aux keys
        return out


# Training helpers, called by train only with --backbone coupled_heads.
def aux_losses(out: dict[str, torch.Tensor],
               batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Deep supervision of the coarse pass with the existing losses and ground-truth keys."""
    from ..losses.dense_losses import heatmap_loss, seg_loss_S, tangent_loss
    losses: dict[str, torch.Tensor] = {}
    if "S0" in out:
        losses["S0"] = seg_loss_S(out["S0"], batch["S_gt"])
        losses["L0"] = heatmap_loss(out["L0"], batch["L_gt"].unsqueeze(1).float())
        losses["T0"] = tangent_loss(out["T0"], batch["T_gt"].float(),
                                    batch["skel"].unsqueeze(1).bool())
        losses["J0"] = heatmap_loss(out["J0"], batch["J_gt"].unsqueeze(1).float())
    return losses


@torch.no_grad()
def ls_disagree(out: dict[str, torch.Tensor], pipe_idx: int) -> float:
    """Logging only: mean |P_L - P_S(pipe)| over voxels that L calls centerline."""
    pL = torch.sigmoid(out["L"][:, 0]).float()
    pS = torch.softmax(out["S"].float(), 1)[:, pipe_idx]
    m = pL > 0.5
    return float((pL[m] - pS[m]).abs().mean()) if m.any() else 0.0
