"""Persistent-homology Betti prior loss on P(pipe) in [0,1].

With filtration f = 1 - P(pipe), the persistence of features beyond the target Betti numbers
is pushed to 0; gradients flow through gudhi cell indices into the torch tensor.
"""
from __future__ import annotations

import gudhi
import numpy as np
import torch


def _persistence_pairs(filt_np: np.ndarray) -> list[np.ndarray]:
    """Regular pairs per dimension as (n_d, 2) flat top-cell indices (birth, death)."""
    # essential pairs are dropped: their loss term would be constant
    cc = gudhi.CubicalComplex(top_dimensional_cells=filt_np)
    cc.persistence(homology_coeff_field=2, min_persistence=0.0)
    regular, _essential = cc.cofaces_of_persistence_pairs()
    return list(regular)


def betti_loss(prob_pipe: torch.Tensor,
               *, beta0_target: int = 1, beta1_target: int = 0,
               max_finite_pairs_per_dim: int = 64,
               eps: float = 1e-6) -> torch.Tensor:
    """Penalize features of prob_pipe ([D,H,W] or [B,1,D,H,W]) beyond the target Betti numbers."""
    if prob_pipe.ndim == 5:
        if prob_pipe.shape[1] != 1:
            raise ValueError(f"need single-channel, got {prob_pipe.shape}")
        prob_pipe = prob_pipe[:, 0]                          # [B, D, H, W]
    if prob_pipe.ndim == 4:
        return torch.stack([
            betti_loss(prob_pipe[b],
                       beta0_target=beta0_target,
                       beta1_target=beta1_target,
                       max_finite_pairs_per_dim=max_finite_pairs_per_dim,
                       eps=eps)
            for b in range(prob_pipe.shape[0])
        ]).mean()

    if prob_pipe.ndim != 3:
        raise ValueError(f"expected 3-/4-/5-d tensor, got {prob_pipe.shape}")

    # high probability is born first
    filt = 1.0 - prob_pipe                                    # [D, H, W], differentiable
    filt_np = filt.detach().cpu().numpy().astype(np.float64)
    # gudhi returns column-major cell indices; permute(2,1,0) plus a row-major flatten
    # makes the torch flat index match them
    filt_flat = filt.permute(2, 1, 0).reshape(-1).contiguous()

    regular = _persistence_pairs(filt_np)
    device = prob_pipe.device
    losses: list[torch.Tensor] = []
    for d, tgt in [(0, beta0_target), (1, beta1_target)]:
        if d >= len(regular):
            continue
        rp = regular[d]
        if rp.size == 0:
            continue
        birth_idx = torch.from_numpy(rp[:, 0].astype(np.int64)).to(device)
        death_idx = torch.from_numpy(rp[:, 1].astype(np.int64)).to(device)
        births = filt_flat[birth_idx]
        deaths = filt_flat[death_idx]
        persistences = (deaths - births).clamp_min(0.0)        # [n]
        if persistences.numel() == 0:
            continue
        order_asc = torch.argsort(persistences)
        # Keep the tgt most persistent features and suppress the rest. Dim 0 already has
        # one essential component, so only beta0_target - 1 regular pairs are kept.
        keep_top = max(0, tgt - (1 if d == 0 else 0))
        suppress_n = persistences.numel() - keep_top
        if suppress_n <= 0:
            continue
        # cap the cost: suppress only the lowest-persistence pairs
        suppress_n = min(suppress_n, max_finite_pairs_per_dim)
        idx = order_asc[:suppress_n]
        losses.append(persistences[idx].pow(2).mean())
    if not losses:
        return prob_pipe.new_zeros(())
    return torch.stack(losses).mean()


# Target Betti numbers of a binary 3D mask: beta0 = 26-connected foreground components,
# beta1 = dim-1 features born at filtration 0 (loops already present in the mask).
def betti_from_mask(mask: np.ndarray) -> tuple[int, int]:
    from scipy.ndimage import label
    m = mask.astype(bool)
    if not m.any():
        return 0, 0
    _, b0 = label(m, structure=np.ones((3, 3, 3), dtype=np.int32))

    filt = (1.0 - m.astype(np.float64))
    cc = gudhi.CubicalComplex(top_dimensional_cells=filt)
    cc.persistence(homology_coeff_field=2, min_persistence=0.0)
    b1 = sum(1 for d, (b, dd) in cc.persistence() if d == 1 and b == 0.0)
    return int(b0), int(b1)
