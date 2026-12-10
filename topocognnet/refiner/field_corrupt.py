"""Field-to-field corruption for the Field Refiner control.

Degrades an ideal occupancy field (NZ, NL, NL) with missed pipe segments, false alarm blobs, boundary
softening, amplitude jitter and a depth shift. It never uses centerlines, junctions or graph structure.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion, gaussian_filter

NZ, NL, VOX = 24, 800, 0.005          # BEV grid: 24 depth bins of 1 cm, 5 mm lateral

DEFAULTS = dict(
    in_mean=0.95,         # amplitude multiplier inside pipes
    in_miss=0.127,        # target share of pipe voxels with P<0.5 (reached via holes)
    fa_blocks=(45, 95),   # false alarm blobs per map
    fa_vol=(60, 620),     # false alarm blob volume (voxels)
    fa_peak=(0.55, 0.95),
    blur_sigma=1.1,       # boundary softening (voxels)
    dz_jitter=0.6,        # sub-voxel depth shift (voxels, 1 voxel = 1 cm)
    hole_n=(3, 11),       # holes per map inside pipes
    hole_vol=(200, 4000), # volume of one hole (voxels)
    hole_deep_p=0.45,     # share of deep holes (push P below 0.5); shallow ones only lower P
    fa_vol_lib=None,      # optional .npy of measured blob volumes; overrides fa_vol
)

_VOL_CACHE: dict = {}


def _fa_vol(c, rng):
    """False alarm blob volume, from the empirical library if given, else uniform in cfg["fa_vol"]."""
    lib = c.get("fa_vol_lib")
    if not lib:
        return rng.uniform(*c["fa_vol"])
    if lib not in _VOL_CACHE:
        _VOL_CACHE[lib] = np.load(lib).astype(np.float32)
    v = _VOL_CACHE[lib]
    return float(v[rng.integers(len(v))])


def load_cfg(path):
    """Load a backbone-specific corruption cfg (JSON), restoring tuples. Returns {} if missing."""
    import json
    from pathlib import Path
    if not path or not Path(path).exists():
        return {}
    d = json.loads(Path(path).read_text())
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}


def _rand_blob(shape, rng, vol):
    """Anisotropic Gaussian blob of about vol voxels. Returns (slices, weights)."""
    r = max((vol / (4 / 3 * np.pi)) ** (1 / 3), 1.0)
    rz = max(int(round(r * rng.uniform(0.4, 1.0))), 0)
    ry = max(int(round(r * rng.uniform(0.8, 2.0))), 1)
    rx = max(int(round(r * rng.uniform(0.8, 2.0))), 1)
    z = rng.integers(0, shape[0]); y = rng.integers(ry + 1, shape[1] - ry - 1)
    x = rng.integers(rx + 1, shape[2] - rx - 1)
    z0, z1 = max(z - rz, 0), min(z + rz + 1, shape[0])
    sl = (slice(z0, z1), slice(y - ry, y + ry + 1), slice(x - rx, x + rx + 1))
    gz = np.exp(-0.5 * ((np.arange(z0, z1) - z) / max(rz / 1.3, .6)) ** 2)
    gy = np.exp(-0.5 * ((np.arange(y - ry, y + ry + 1) - y) / max(ry / 1.5, .7)) ** 2)
    gx = np.exp(-0.5 * ((np.arange(x - rx, x + rx + 1) - x) / max(rx / 1.5, .7)) ** 2)
    return sl, (gz[:, None, None] * gy[None, :, None] * gx[None, None, :]).astype(np.float32)


def corrupt_field(clean: np.ndarray, rng=None, severity: float = 1.0,
                  cfg: dict | None = None) -> np.ndarray:
    """Ideal occupancy (NZ,NL,NL) float32 in [0,1] -> degraded occupancy field."""
    rng = rng or np.random.default_rng(0)
    c = {**DEFAULTS, **(cfg or {})}
    f = clean.astype(np.float32).copy()
    inside = f > 0.5

    # 1. Missed segments: low-response blobs centred on pipe voxels (no pipe direction needed).
    idx = np.argwhere(inside)
    if len(idx):
        n_hole = int(rng.integers(*c["hole_n"]) * severity)
        for _ in range(n_hole):
            p = idx[rng.integers(len(idx))]
            sl, w = _rand_blob(f.shape, rng, vol=rng.uniform(*c["hole_vol"]) * severity)
            dz = int(p[0] - (sl[0].start + sl[0].stop) // 2)
            dy = int(p[1] - (sl[1].start + sl[1].stop) // 2)
            dx = int(p[2] - (sl[2].start + sl[2].stop) // 2)
            z0 = np.clip(sl[0].start + dz, 0, f.shape[0]); z1 = np.clip(sl[0].stop + dz, 0, f.shape[0])
            y0 = np.clip(sl[1].start + dy, 0, f.shape[1]); y1 = np.clip(sl[1].stop + dy, 0, f.shape[1])
            x0 = np.clip(sl[2].start + dx, 0, f.shape[2]); x1 = np.clip(sl[2].stop + dx, 0, f.shape[2])
            if z1 <= z0 or y1 <= y0 or x1 <= x0:
                continue
            ww = w[:z1 - z0, :y1 - y0, :x1 - x0]
            # Deep holes drive the miss rate, shallow ones only lower the mean P; a single
            # depth range cannot match both statistics.
            deep = rng.random() < c["hole_deep_p"]
            depth = rng.uniform(0.75, 1.0) if deep else rng.uniform(0.15, 0.45)
            f[z0:z1, y0:y1, x0:x1] *= (1.0 - depth * ww)

    # 2. Amplitude jitter inside pipes
    f[inside] *= rng.normal(c["in_mean"], 0.08, size=int(inside.sum())).clip(0.3, 1.0)

    # 3. False alarm blobs
    n_fa = int(rng.integers(*c["fa_blocks"]) * severity)
    for _ in range(n_fa):
        sl, w = _rand_blob(f.shape, rng, vol=_fa_vol(c, rng))
        peak = rng.uniform(*c["fa_peak"])
        f[sl] = np.maximum(f[sl], peak * w)

    # 4. Light boundary softening (fused field boundaries are sharp)
    if c["blur_sigma"] > 0:
        # Keep the pipe core; a global blur would also lower P inside pipes
        g = gaussian_filter(f, sigma=(0.5, c["blur_sigma"], c["blur_sigma"]))
        core = binary_erosion(f > 0.5, iterations=2)
        f = np.where(core, f, np.maximum(f, g))

    # 5. Sub-voxel depth shift of the whole field
    s = float(rng.normal(0, c["dz_jitter"]))
    if abs(s) > 0.05:
        k = int(np.floor(abs(s))); frac = abs(s) - k; sgn = 1 if s > 0 else -1
        g = np.roll(f, sgn * k, axis=0)
        g2 = np.roll(f, sgn * (k + 1), axis=0)
        f = (1 - frac) * g + frac * g2

    return np.clip(f, 0.0, 1.0).astype(np.float32)


def ideal_field_from_clean(clean_edges, nz: int = NZ, nl: int = NL) -> np.ndarray:
    """Ground-truth pipe geometry -> ideal occupancy field (24 BEV depth bins), the training target."""
    occ = np.zeros((nz, nl, nl), np.float32)
    zz, yy, xx = np.mgrid[0:nz, 0:nl, 0:nl]
    for pl, r in clean_edges:
        pl = np.asarray(pl, float)
        if len(pl) < 2:
            continue
        r = float(max(r, 0.008))
        seg = np.linalg.norm(np.diff(pl, axis=0), axis=1)
        for i, L in enumerate(seg):
            for t in np.linspace(0, 1, max(int(L / 0.01), 1), endpoint=False):
                p = pl[i] + t * (pl[i + 1] - pl[i])
                cz = int(p[0] / 0.01); cy = int(p[1] / VOX); cx = int(p[2] / VOX)
                kz = int(np.ceil(r / 0.01)) + 1; kk = int(np.ceil(r / VOX)) + 1
                z0, z1 = max(cz - kz, 0), min(cz + kz + 1, nz)
                y0, y1 = max(cy - kk, 0), min(cy + kk + 1, nl)
                x0, x1 = max(cx - kk, 0), min(cx + kk + 1, nl)
                if z1 <= z0 or y1 <= y0 or x1 <= x0:
                    continue
                d2 = (((zz[z0:z1, y0:y1, x0:x1] + .5) * 0.01 - p[0]) ** 2
                      + ((yy[z0:z1, y0:y1, x0:x1] + .5) * VOX - p[1]) ** 2
                      + ((xx[z0:z1, y0:y1, x0:x1] + .5) * VOX - p[2]) ** 2)
                occ[z0:z1, y0:y1, x0:x1] = np.maximum(
                    occ[z0:z1, y0:y1, x0:x1], (d2 <= r * r).astype(np.float32))
    return occ
