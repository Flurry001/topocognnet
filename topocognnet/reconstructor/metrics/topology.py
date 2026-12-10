"""Cheap topology summaries without gudhi: beta0 error and spurious components."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label


_CONN_26 = np.ones((3, 3, 3), dtype=np.int32)


def count_components(mask: np.ndarray) -> int:
    """Number of 26-connected components in 3D."""
    if not mask.any():
        return 0
    _, n = label(mask.astype(bool), structure=_CONN_26)
    return int(n)


def beta0_error(pred_bin: np.ndarray, gt_bin: np.ndarray) -> int:
    return abs(count_components(pred_bin) - count_components(gt_bin))


def spurious_components(pred_bin: np.ndarray, gt_bin: np.ndarray,
                        min_voxels: int = 5) -> int:
    """Predicted components of at least min_voxels that touch no ground-truth voxel."""
    if not pred_bin.any():
        return 0
    lab, n = label(pred_bin.astype(bool), structure=_CONN_26)
    out = 0
    for i in range(1, n + 1):
        m = (lab == i)
        if m.sum() < min_voxels:
            continue
        if not (m & gt_bin.astype(bool)).any():
            out += 1
    return out
