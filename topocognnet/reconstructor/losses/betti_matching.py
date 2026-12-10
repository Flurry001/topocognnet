"""Spatially aware Betti-matching loss (practical approximation of Stucki et al., ICML 2024).

Persistence pairs of prediction and target are matched by birth-cell position: matched pairs
align persistence, spurious predicted pairs are suppressed, missed target pairs are pulled in.
"""
from __future__ import annotations

import gudhi
import numpy as np
import torch


def _pairs_with_coords(filt_t: torch.Tensor):
    """Run gudhi on a 3D filtration; per dimension return (birth_idx, death_idx, birth_zyx)."""
    D, H, W = filt_t.shape
    filt_np = filt_t.detach().cpu().numpy().astype(np.float64)
    cc = gudhi.CubicalComplex(top_dimensional_cells=filt_np)
    cc.persistence(homology_coeff_field=2, min_persistence=0.0)
    regular, _ess = cc.cofaces_of_persistence_pairs()

    out = []
    for d in range(3):
        if d >= len(regular):
            out.append((None, None, None))
            continue
        rp = regular[d]
        if rp is None or rp.size == 0:
            out.append((None, None, None))
            continue
        b = rp[:, 0].astype(np.int64)
        de = rp[:, 1].astype(np.int64)
        # flat index (row-major after permute(2,1,0), as in topo_ph) -> (z, y, x)
        x = b // (H * D)
        rem = b % (H * D)
        y = rem // D
        z = rem % D
        coords = np.stack([z, y, x], axis=1)            # [n,3]
        out.append((b, de, coords))
    return out


def _flat_index_tensor(filt_t: torch.Tensor) -> torch.Tensor:
    """Differentiable 1D view in gudhi's flat-index order."""
    D, H, W = filt_t.shape
    return filt_t.permute(2, 1, 0).reshape(-1).contiguous()


def _match(coords_p: np.ndarray, coords_t: np.ndarray, max_dist: float):
    """Greedy nearest matching by birth coordinates; returns (matched, unmatched_p, unmatched_t)."""
    if coords_p is None and coords_t is None:
        return [], [], []
    if coords_p is None:
        return [], [], list(range(len(coords_t)))
    if coords_t is None:
        return [], list(range(len(coords_p))), []
    dist = np.linalg.norm(coords_p[:, None, :] - coords_t[None, :, :], axis=2)
    matched, used_t = [], set()
    order = np.argsort(dist.min(axis=1))
    for i in order:
        j = int(np.argmin(dist[i]))
        if j in used_t or dist[i, j] > max_dist:
            continue
        used_t.add(j)
        matched.append((i, j))
    um_p = [i for i in range(len(coords_p)) if i not in {m[0] for m in matched}]
    um_t = [j for j in range(len(coords_t)) if j not in used_t]
    return matched, um_p, um_t


def _bm_one(prob: torch.Tensor, target: torch.Tensor, *,
            dims=(0, 1), max_dist: float = 3.0,
            max_pairs: int = 96, eps: float = 1e-6) -> torch.Tensor:
    """Betti-matching loss for one [D,H,W] sample."""
    fp = 1.0 - prob                                  # pred filtration (differentiable)
    ft = 1.0 - target                                # target filtration
    fp_flat = _flat_index_tensor(fp)
    ft_flat = _flat_index_tensor(ft)

    pairs_p = _pairs_with_coords(fp)
    pairs_t = _pairs_with_coords(ft)

    terms: list[torch.Tensor] = []
    for d in dims:
        bp, dp, cp = pairs_p[d]
        bt, dt, ct = pairs_t[d]
        # keep the most persistent pairs to bound the cost
        if bp is not None and len(bp) > max_pairs:
            pers = (fp_flat[torch.from_numpy(dp)] - fp_flat[torch.from_numpy(bp)]
                    ).detach().cpu().numpy()
            keep = np.argsort(-pers)[:max_pairs]
            bp, dp, cp = bp[keep], dp[keep], cp[keep]
        if bt is not None and len(bt) > max_pairs:
            bt, dt, ct = bt[:max_pairs], dt[:max_pairs], ct[:max_pairs]

        matched, um_p, um_t = _match(cp, ct, max_dist)

        # matched: align persistence with the target
        for i, j in matched:
            pp = fp_flat[int(dp[i])] - fp_flat[int(bp[i])]
            pt = float(ft_flat[int(dt[j])] - ft_flat[int(bt[j])])
            terms.append((pp - pt).pow(2))
        # spurious predicted features: push persistence to 0
        for i in um_p:
            pp = (fp_flat[int(dp[i])] - fp_flat[int(bp[i])]).clamp_min(0.0)
            terms.append(pp.pow(2))
        # missed target features: raise the predicted persistence at the target's cells
        for j in um_t:
            pp = fp_flat[int(dt[j])] - fp_flat[int(bt[j])]
            terms.append((1.0 - pp).clamp_min(0.0).pow(2))

    if not terms:
        return prob.new_zeros(())
    return torch.stack(terms).mean()


def betti_matching_loss(prob_pipe: torch.Tensor, target_pipe: torch.Tensor, *,
                        dims=(0, 1), max_dist: float = 3.0,
                        max_pairs: int = 96) -> torch.Tensor:
    """Betti-matching loss; P(pipe) in [0,1] and a 0/1 target, [D,H,W], [B,D,H,W] or [B,1,D,H,W]."""
    if prob_pipe.ndim == 5:
        prob_pipe = prob_pipe[:, 0]
    if target_pipe.ndim == 5:
        target_pipe = target_pipe[:, 0]
    if prob_pipe.ndim == 4:
        return torch.stack([
            betti_matching_loss(prob_pipe[b], target_pipe[b],
                                dims=dims, max_dist=max_dist, max_pairs=max_pairs)
            for b in range(prob_pipe.shape[0])
        ]).mean()
    if prob_pipe.ndim != 3:
        raise ValueError(f"expected 3/4/5-d, got {prob_pipe.shape}")
    return _bm_one(prob_pipe, target_pipe.float(),
                   dims=dims, max_dist=max_dist, max_pairs=max_pairs)
