"""Per-voxel loss weights that favour a thin pipe lying next to a thicker, stronger reflector.

Weights use ground-truth geometry only and are >= 1 inside a band around each pipe (pipe body
plus a thin shell), 1 elsewhere. Geometry factors are cached per sample; weights are cheap.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Cache format version; bump it when the neighbour window or band definition changes.
WEAKW_VERSION = 1
CACHE_NAME = f"weakw_v{WEAKW_VERSION}.npz"

# Neighbour window in meters (lateral 4-12 cm, depth within 4 cm); baked into the cache.
LAT_MIN_M = 0.04
LAT_MAX_M = 0.12
DZ_M = 0.04

# Median pipe radius of the training set (meters).
R_REF_DEFAULT = 0.020


def _neighbor_ratio_per_skel(pz, py, px, r, owner, iso_m: float) -> np.ndarray:
    """Per skeleton voxel: radius of the thickest neighbour over its own radius (1.0 if none).

    pz/py/px are [N] voxel coordinates, r the [N] pipe radius in meters, owner the [N] pipe id.
    """
    n = len(r)
    out = np.ones(n, dtype=np.float32)
    if n == 0:
        return out
    zs = pz.astype(np.float32) * iso_m
    ys = py.astype(np.float32) * iso_m
    xs = px.astype(np.float32) * iso_m
    owners = np.unique(owner)
    if len(owners) < 2:
        return out
    # per-pipe radius; the median only adds robustness
    rad_of = {int(o): float(np.median(r[owner == o])) for o in owners}
    for o in owners:
        ia = np.flatnonzero(owner == o)
        ra = rad_of[int(o)]
        if ra <= 0:
            continue
        # only strictly thicker pipes can mask this one
        cand = np.flatnonzero((owner != o) & (r > ra))
        if cand.size == 0:
            continue
        cz, cy, cx, cr = zs[cand], ys[cand], xs[cand], r[cand]
        best = np.zeros(ia.size, dtype=np.float32)
        # chunked to bound N_A x N_B memory
        for s in range(0, ia.size, 512):
            sl = ia[s:s + 512]
            dz = np.abs(zs[sl][:, None] - cz[None, :])
            dy = ys[sl][:, None] - cy[None, :]
            dx = xs[sl][:, None] - cx[None, :]
            lat = np.sqrt(dy * dy + dx * dx)
            ok = (dz <= DZ_M) & (lat >= LAT_MIN_M) & (lat <= LAT_MAX_M)
            best[s:s + 512] = np.where(ok, cr[None, :], 0.0).max(axis=1)
        out[ia] = np.maximum(1.0, best / ra)
    return out


def compute_weak_factors(skel: np.ndarray, R_gt: np.ndarray,
                         pipe_owner: np.ndarray, *, iso_m: float = 0.005,
                         margin_vox: float = 2.0
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Ground-truth (r_near, ratio_near), both [D,H,W] float32, 0 outside the band."""
    from scipy.ndimage import distance_transform_edt
    shape = skel.shape
    r_near = np.zeros(shape, dtype=np.float32)
    ratio_near = np.zeros(shape, dtype=np.float32)
    if not skel.any():
        return r_near, ratio_near
    pz, py, px = np.nonzero(skel)
    r = R_gt[pz, py, px].astype(np.float32)
    owner = pipe_owner[pz, py, px].astype(np.int64)
    ratio_s = _neighbor_ratio_per_skel(pz, py, px, r, owner, iso_m)

    r_skel = np.zeros(shape, dtype=np.float32)
    ratio_skel = np.zeros(shape, dtype=np.float32)
    r_skel[pz, py, px] = r
    ratio_skel[pz, py, px] = ratio_s

    dist_vox, (iz, iy, ix) = distance_transform_edt(
        ~skel, sampling=(1.0, 1.0, 1.0), return_indices=True)
    r_prop = r_skel[iz, iy, ix]
    ratio_prop = ratio_skel[iz, iy, ix]
    # band = pipe body plus a shell of margin_vox voxels
    in_band = (dist_vox * iso_m) <= (r_prop + margin_vox * iso_m)
    r_near[in_band] = r_prop[in_band]
    ratio_near[in_band] = ratio_prop[in_band]
    return r_near, ratio_near


def load_or_build_factors(sample_dir: Path, lab, *, iso_m: float = 0.005,
                          margin_vox: float = 2.0, write_cache: bool = True
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Load dense/weakw_v{V}.npz, or compute the factors and try to cache them."""
    cache = Path(sample_dir) / "dense" / CACHE_NAME
    if cache.exists():
        try:
            z = np.load(cache)
            if (float(z["margin_vox"]) == float(margin_vox)
                    and float(z["iso_m"]) == float(iso_m)):
                return (z["r_near"].astype(np.float32),
                        z["ratio_near"].astype(np.float32))
        except (OSError, ValueError, KeyError):
            pass
    r_near, ratio_near = compute_weak_factors(
        lab["skel"].astype(bool), lab["R_gt"].astype(np.float32),
        lab["pipe_owner"].astype(np.int64), iso_m=iso_m, margin_vox=margin_vox)
    if write_cache:
        # Atomic write via a temp file and os.replace, so parallel DataLoader workers
        # never read a partial file.
        import os
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                tmp, r_near=r_near.astype(np.float16),
                ratio_near=ratio_near.astype(np.float16),
                margin_vox=np.float32(margin_vox), iso_m=np.float32(iso_m),
                lat_min=np.float32(LAT_MIN_M), lat_max=np.float32(LAT_MAX_M),
                dz=np.float32(DZ_M))
            os.replace(tmp, cache)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return r_near, ratio_near


def weights_from_factors(r_near: np.ndarray, ratio_near: np.ndarray, *,
                         r_ref: float = R_REF_DEFAULT, p: float = 1.0,
                         cap_r: float = 4.0, lam: float = 3.0,
                         ratio_thresh: float = 1.5, w_cap: float = 8.0
                         ) -> np.ndarray:
    """w = clip(clip((r_ref/r)^p, 1, cap_r) * (lam if ratio > ratio_thresh else 1), 1, w_cap).

    w is 1 outside the band (r_near == 0) and never below 1, so the weighted loss does not shrink.
    """
    w = np.ones(r_near.shape, dtype=np.float32)
    m = r_near > 0
    if not m.any():
        return w
    rr = r_near[m]
    wr = np.clip((float(r_ref) / np.maximum(rr, 1e-6)) ** float(p), 1.0, float(cap_r))
    if lam != 1.0:
        wr = np.where(ratio_near[m] > float(ratio_thresh), wr * float(lam), wr)
    w[m] = np.clip(wr, 1.0, float(w_cap))
    return w
