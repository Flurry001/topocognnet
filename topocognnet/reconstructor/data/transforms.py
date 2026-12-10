"""Per-channel normalization and physics-aware augmentation for Patch Reconstructor inputs.

Depth (z) flips are off by default; x/y flips, xy rotations, noise and dropout are allowed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def zscore(x: np.ndarray, mean: float, std: float, eps: float = 1e-6) -> np.ndarray:
    return ((x - mean) / max(std, eps)).astype(np.float32)


def robust_percentile(x: np.ndarray, lo: float = 1.0, hi: float = 99.0,
                      *, clip: bool = True) -> np.ndarray:
    a = np.percentile(x, lo)
    b = np.percentile(x, hi)
    if b - a < 1e-9:
        return np.zeros_like(x, dtype=np.float32)
    y = (x - a) / (b - a)
    if clip:
        y = np.clip(y, 0.0, 1.0)
    return y.astype(np.float32)


def normalize_channels(input_volume: np.ndarray, mode: str,
                       stats: list[tuple[float, float]] | None = None) -> np.ndarray:
    """input [C, D, H, W] -> normalized float32."""
    if input_volume.ndim != 4:
        raise ValueError(f"need [C,D,H,W], got {input_volume.shape}")
    out = np.empty_like(input_volume, dtype=np.float32)
    for c in range(input_volume.shape[0]):
        x = input_volume[c]
        if mode == "none":
            out[c] = x.astype(np.float32)
        elif mode == "zscore":
            if stats is None:
                m, s = float(x.mean()), float(x.std())
            else:
                m, s = stats[c]
            out[c] = zscore(x, m, s)
        elif mode == "robust_percentile":
            out[c] = robust_percentile(x)
        else:
            raise ValueError(f"unknown norm mode {mode}")
    return out


@dataclass
class AugConfig:
    enable:              bool  = True
    flips_xy:            bool  = True
    flip_z:              bool  = False   # off: depth has a physical direction
    rot90_xy:            bool  = True
    gauss_noise_std:     float = 0.0
    trace_dropout_p:     float = 0.0
    # domain randomization
    clutter_injection_p: float = 0.0          # probability of adding clutter
    clutter_n_horiz:     int   = 1            # mean number of horizontal reflector slabs
    clutter_n_blobs:     int   = 3            # mean number of defocused blobs
    clutter_intensity:   float = 0.3          # peak amplitude relative to the channel max
    gain_jitter:         float = 0.0          # relative multiplicative gain +-x
    gamma_jitter:        float = 0.0          # contrast: x = x^(1+u), u ~ U(-g, g)
    trace_dropout_per_voxel_p: float = 0.0    # voxel-level stand-in for trace dropout


# Fields moved with the volume under flips and rotations. T_gt is a vector field whose
# components must be transformed as well.
_SCALAR_FIELDS = ("S_gt", "L_gt", "skel", "R_gt", "J_gt", "Jt_gt", "M_gt",
                  "pipe_owner", "nearest_pipe")
_VECTOR_FIELD = "T_gt"   # shape [3,D,H,W], components (z, y, x)


def _flip_volume(arr: np.ndarray, axis_dhw: int) -> np.ndarray:
    """Flip a [..., D, H, W] array along axis_dhw in {0, 1, 2}."""
    nd = arr.ndim
    return np.flip(arr, axis=nd - 3 + axis_dhw).copy()


def _rot90_dhw(arr: np.ndarray, k: int, axis_a: int, axis_b: int) -> np.ndarray:
    """Rotate the last three (D,H,W) axes by k * 90 degrees in the (axis_a, axis_b) plane."""
    nd = arr.ndim
    return np.rot90(arr, k=k, axes=(nd - 3 + axis_a, nd - 3 + axis_b)).copy()


def apply_augment(sample: dict, cfg: AugConfig, rng: np.random.Generator) -> dict:
    """Transform sample in place and return it."""
    if not cfg.enable:
        return sample

    # flips
    flip_y = cfg.flips_xy and rng.random() < 0.5
    flip_x = cfg.flips_xy and rng.random() < 0.5
    flip_z = cfg.flip_z and rng.random() < 0.5
    for axis_dhw, do, vec_idx in [(0, flip_z, 0), (1, flip_y, 1), (2, flip_x, 2)]:
        if not do:
            continue
        for k in list(sample.keys()):
            v = sample[k]
            if not isinstance(v, np.ndarray):
                continue
            if k == _VECTOR_FIELD:
                v = _flip_volume(v, axis_dhw)
                v[vec_idx] *= -1.0
                sample[k] = v
            elif k in _SCALAR_FIELDS or k == "input":
                sample[k] = _flip_volume(v, axis_dhw)

    # 90-degree rotation in the xy plane (z fixed)
    if cfg.rot90_xy:
        k = int(rng.integers(0, 4))
        if k:
            for key, val in list(sample.items()):
                if not isinstance(val, np.ndarray):
                    continue
                if key == _VECTOR_FIELD:
                    val = _rot90_dhw(val, k, axis_a=1, axis_b=2)
                    # rotate the (y, x) tangent components as well
                    cy, cx = val[1].copy(), val[2].copy()
                    for _ in range(k):
                        cy, cx = -cx, cy
                    val[1], val[2] = cy, cx
                    sample[key] = val
                elif key in _SCALAR_FIELDS or key == "input":
                    sample[key] = _rot90_dhw(val, k, axis_a=1, axis_b=2)

    # additive Gaussian noise on the input only
    if cfg.gauss_noise_std > 0 and "input" in sample:
        sample["input"] = sample["input"] + rng.normal(
            0.0, cfg.gauss_noise_std, sample["input"].shape
        ).astype(np.float32)

    # domain randomization
    if "input" in sample:
        if cfg.gain_jitter > 0:
            g = 1.0 + rng.uniform(-cfg.gain_jitter, cfg.gain_jitter,
                                  (sample["input"].shape[0], 1, 1, 1)).astype(np.float32)
            sample["input"] = sample["input"] * g
        if cfg.gamma_jitter > 0:
            # gamma only makes sense for x >= 0, so apply it to the positive part
            x = sample["input"].clip(min=0.0)
            u = float(rng.uniform(-cfg.gamma_jitter, cfg.gamma_jitter))
            sample["input"] = (x ** (1.0 + u)).astype(np.float32) \
                              + (sample["input"] - x)
        if cfg.trace_dropout_per_voxel_p > 0:
            keep = (rng.random(sample["input"].shape[1:])
                    > cfg.trace_dropout_per_voxel_p).astype(np.float32)
            sample["input"] = sample["input"] * keep[None]
        if cfg.clutter_injection_p > 0 and rng.random() < cfg.clutter_injection_p:
            sample["input"] = _inject_clutter(sample["input"], rng,
                                              n_horiz=cfg.clutter_n_horiz,
                                              n_blobs=cfg.clutter_n_blobs,
                                              intensity=cfg.clutter_intensity)

    return sample


# Clutter injection on the network input [C, D, H, W]. Unfocused clutter in a BPA volume mostly
# looks like thin horizontal bands at fixed depth (layers) and defocused blobs; both are added here.
def _inject_clutter(volume: np.ndarray, rng: np.random.Generator, *,
                    n_horiz: int, n_blobs: int, intensity: float) -> np.ndarray:
    C, D, H, W = volume.shape
    out = volume.copy()
    # horizontal reflectors: thin slabs at random depths
    nh = max(0, int(rng.poisson(max(n_horiz, 1e-6))))
    for _ in range(nh):
        z = int(rng.integers(D // 8, max(D - D // 8, D // 8 + 1)))
        thick = int(rng.integers(1, 3))
        sign = 1.0 if rng.random() > 0.5 else -1.0
        amp = float(rng.uniform(0.3, 1.0)) * intensity * sign
        # soft profile across the slab instead of a sharp step
        for dz in range(-thick, thick + 1):
            zz = z + dz
            if 0 <= zz < D:
                w = (1.0 - abs(dz) / (thick + 1))
                out[:, zz, :, :] = out[:, zz, :, :] + amp * w
    # blobs: Gaussian bumps with random sigma at random (z, y, x)
    nb = max(0, int(rng.poisson(max(n_blobs, 1e-6))))
    for _ in range(nb):
        cz = float(rng.uniform(0, D - 1))
        cy = float(rng.uniform(0, H - 1))
        cx = float(rng.uniform(0, W - 1))
        sz = float(rng.uniform(1.0, 3.0))
        sy = float(rng.uniform(1.5, 4.0))
        sx = float(rng.uniform(1.5, 4.0))
        amp = float(rng.uniform(0.4, 1.0)) * intensity
        # rasterize only a small box around the center
        z0 = max(0, int(cz - 3 * sz)); z1 = min(D, int(cz + 3 * sz) + 1)
        y0 = max(0, int(cy - 3 * sy)); y1 = min(H, int(cy + 3 * sy) + 1)
        x0 = max(0, int(cx - 3 * sx)); x1 = min(W, int(cx + 3 * sx) + 1)
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            continue
        zz, yy, xx = np.meshgrid(np.arange(z0, z1), np.arange(y0, y1),
                                 np.arange(x0, x1), indexing="ij")
        g = np.exp(-(((zz - cz) / sz) ** 2 +
                     ((yy - cy) / sy) ** 2 +
                     ((xx - cx) / sx) ** 2) / 2.0).astype(np.float32)
        out[:, z0:z1, y0:y1, x0:x1] = out[:, z0:z1, y0:y1, x0:x1] + amp * g[None]
    return out.astype(np.float32)
