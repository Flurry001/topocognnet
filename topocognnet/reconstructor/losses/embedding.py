"""Discriminative strand-embedding loss (De Brabandere et al., 2017) with a depth margin.

Voxels of one pipe are pulled together and different pipes pushed apart; pipe pairs that
overlap in the xy projection but are separated in depth (pass-overs) get a larger margin.
"""
from __future__ import annotations

import torch


def _voxel_coords(shape, device) -> torch.Tensor:
    """(z,y,x) voxel coordinates [N, 3], N = D*H*W, in reshape(-1) order."""
    D, H, W = shape
    zz, yy, xx = torch.meshgrid(
        torch.arange(D, device=device, dtype=torch.float32),
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack([zz.reshape(-1), yy.reshape(-1), xx.reshape(-1)], dim=1)


def _embedding_loss_one(emb: torch.Tensor, lab: torch.Tensor, coords: torch.Tensor,
                        *, delta_v: float, delta_d: float, delta_d_high: float,
                        xy_overlap_vox: float, z_gap_vox: float,
                        alpha: float, beta: float, gamma: float,
                        normalize: bool = True) -> torch.Tensor:
    """One sample: emb [d,D,H,W], lab [D,H,W] int (-1 = background), coords [N,3]."""
    d = emb.shape[0]
    if normalize:                                    # unit sphere keeps the loss bounded
        emb = emb / emb.norm(dim=0, keepdim=True).clamp_min(1e-6)
    E = emb.reshape(d, -1).t()                       # [N, d]
    labf = lab.reshape(-1)
    ids = torch.unique(labf[labf >= 0])
    if ids.numel() == 0:
        return emb.sum() * 0.0

    means, boxes = [], []
    l_var = emb.new_zeros(())
    for c in ids:
        m = labf == c
        ec = E[m]                                    # [n_c, d]
        mu = ec.mean(0)
        means.append(mu)
        dist = (ec - mu).norm(dim=1)
        l_var = l_var + (dist - delta_v).clamp_min(0.0).pow(2).mean()
        cc = coords[m]                               # [n_c, 3] (z,y,x)
        boxes.append((cc[:, 0].min(), cc[:, 0].max(),    # z range
                      cc[:, 1].min(), cc[:, 1].max(),    # y range
                      cc[:, 2].min(), cc[:, 2].max()))   # x range
    l_var = l_var / ids.numel()
    means = torch.stack(means, dim=0)                # [C, d]
    l_reg = means.norm(dim=1).mean()

    C = means.shape[0]
    if C < 2:
        return alpha * l_var + gamma * l_reg

    l_dist = emb.new_zeros(())
    n_pairs = 0
    for i in range(C):
        zi0, zi1, yi0, yi1, xi0, xi1 = boxes[i]
        for j in range(i + 1, C):
            zj0, zj1, yj0, yj1, xj0, xj1 = boxes[j]
            # xy bounding boxes overlap (with xy_overlap_vox tolerance)
            xy_overlap = ((yi0 - xy_overlap_vox <= yj1) & (yj0 - xy_overlap_vox <= yi1) &
                          (xi0 - xy_overlap_vox <= xj1) & (xj0 - xy_overlap_vox <= xi1))
            # depth ranges separated by more than z_gap_vox
            z_gap = torch.maximum(zi0, zj0) - torch.minimum(zi1, zj1)
            z_far = z_gap > z_gap_vox
            # pass-over pairs get the larger margin
            margin = delta_d_high if bool(xy_overlap & z_far) else delta_d
            dij = (means[i] - means[j]).norm()
            l_dist = l_dist + (2 * margin - dij).clamp_min(0.0).pow(2)
            n_pairs += 1
    l_dist = l_dist / max(n_pairs, 1)
    return alpha * l_var + beta * l_dist + gamma * l_reg


def embedding_loss(emb: torch.Tensor, inst_gt: torch.Tensor, *,
                   delta_v: float = 0.1, delta_d: float = 0.5,
                   delta_d_high: float = 0.8,
                   xy_overlap_vox: float = 1.0, z_gap_vox: float = 2.0,
                   alpha: float = 1.0, beta: float = 1.0,
                   gamma: float = 0.001, normalize: bool = True) -> torch.Tensor:
    """Depth-margin embedding loss; emb [B,d,D,H,W] raw, inst_gt [B,D,H,W] strand id or -1."""
    # Margins are on the unit sphere: pull within delta_v of the strand mean, push means
    # apart to >= 2*delta_d (pass-over pairs >= 2*delta_d_high).
    B = emb.shape[0]
    coords = _voxel_coords(emb.shape[2:], emb.device)
    out = emb.new_zeros(())
    for b in range(B):
        out = out + _embedding_loss_one(
            emb[b], inst_gt[b], coords,
            delta_v=delta_v, delta_d=delta_d, delta_d_high=delta_d_high,
            xy_overlap_vox=xy_overlap_vox, z_gap_vox=z_gap_vox,
            alpha=alpha, beta=beta, gamma=gamma, normalize=normalize)
    return out / B
