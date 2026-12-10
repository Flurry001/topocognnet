"""Back-projection (BPA, delay-and-sum migration) of a 16x16 A-scan patch.

The TX-RX midpoint is the effective antenna position.
"""

import math
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import hilbert


# Physical constants of the scan.
C = 299_792_458.0
DX = 0.005
EPS_R = 4.0
DT = DX / (C * math.sqrt(3))            # ~9.626e-12 s
V = C / math.sqrt(EPS_R)                # wave speed in soil
GATE_S = int(1.5e-9 / DT)               # early-time gate (~155 samples)

# Zero the top 3 cm: the surface reflection is the strongest return and would otherwise form
# an isosurface slab that hides the pipes.
MUTE_TOP_M = 0.03

# Reconstruction grid in scene coordinates over the 32x32x24 cm core.
NRX, NRY, NRZ = 64, 64, 48
X_REC = np.linspace(0.0, 0.32, NRX, dtype=np.float64)
Y_REC = np.linspace(0.0, 0.32, NRY, dtype=np.float64)
Z_REC = np.linspace(0.0, 0.24, NRZ, dtype=np.float64)

# 16x16 antenna grid in scene (y, x): TX = (j*0.02, i*0.02), RX = (j*0.02, 0.10 + i*0.02).
# The TX-RX midpoint is used as the effective antenna position.
N_ANT_X = N_ANT_Y = 16
ANT_STEP = 0.02
TX_X0_SCENE = 0.0
TX_Y0_SCENE = 0.0
RX_OFFSET_X = 0.10
ANT_X_SCENE = TX_X0_SCENE + 0.5 * RX_OFFSET_X + np.arange(N_ANT_X) * ANT_STEP   # 0.05, 0.07, ..., 0.35
ANT_Y_SCENE = TX_Y0_SCENE + np.arange(N_ANT_Y) * ANT_STEP                       # 0.00, 0.02, ..., 0.30


def load_scan(scan_h5: Path, source: str = "ascan") -> np.ndarray:
    """Load the ``[N_Y, N_X, N_t]`` A-scan, apply the early-time gate and max-normalize.

    Keep ``source="ascan"`` for BPA: the sliding-window background subtraction in ``ascan_bgr``
    (9-trace window on 16-trace lines) removes ~80% of the pipe signal and lowers BPA AUC.
    """
    with h5py.File(scan_h5, "r") as f:
        key = source if source in f else "ascan"
        a = f[key][:].astype(np.float64)
    a[:, :, :GATE_S] = 0.0
    # per-sample max normalization to [-1, 1]
    mx = np.abs(a).max()
    if mx > 0:
        a = a / mx
    return a


def read_soil_eps(scan_h5: Path, default: float = EPS_R) -> float:
    with h5py.File(scan_h5, "r") as f:
        return float(f.attrs.get("soil_eps_r", default))


def mute_top(vol: np.ndarray, mute_top_m: float = MUTE_TOP_M) -> np.ndarray:
    """Zero the top ``mute_top_m`` metres and renormalize; vol axes are (X, Y, Z)."""
    if mute_top_m <= 0:
        return vol
    nz = int(round(mute_top_m / (Z_REC[1] - Z_REC[0])))
    out = vol.copy()
    out[:, :, :nz] = 0.0
    mx = out.max()
    return (out / mx).astype(np.float32) if mx > 1e-12 else out


def run_bpa(ascan: np.ndarray, eps_r: float = EPS_R) -> np.ndarray:
    """``ascan [16,16,N_t]`` -> ``volume [NRX, NRY, NRZ]`` normalized to [0, 1].

    Keep ``eps_r=4.0``. The per-sample ``soil_eps_r`` scored worse and was unstable, likely
    because it does not match the propagation speed in heterogeneous soil. Calibrate the
    velocity before changing it.
    """
    n_y, n_x, nt = ascan.shape
    assert (n_y, n_x) == (N_ANT_Y, N_ANT_X), f"expected 16x16 grid, got {n_y}x{n_x}"
    v_soil = C / math.sqrt(eps_r)

    # flatten antennas; ascan axes are (Y, X, t)
    ay_grid, ax_grid = np.meshgrid(ANT_Y_SCENE, ANT_X_SCENE, indexing="ij")
    ant_xy = np.stack([ax_grid.ravel(), ay_grid.ravel()], axis=-1)   # (256, 2): (ant_x, ant_y)
    ascan_flat = ascan.reshape(-1, nt)                                # (256, 417)

    volume = np.zeros((NRX, NRY, NRZ), dtype=np.float64)
    vx = X_REC[:, None] * np.ones(NRY)[None, :]                       # (64, 64)
    vy = np.ones(NRX)[:, None] * Y_REC[None, :]                       # (64, 64)

    for iz, zp in enumerate(Z_REC):
        dx = vx[:, :, None] - ant_xy[None, None, :, 0]                # (64, 64, 256)
        dy = vy[:, :, None] - ant_xy[None, None, :, 1]
        dist = np.sqrt(dx * dx + dy * dy + zp * zp)
        # round-trip time -> sample index
        t_idx = (2.0 * dist / v_soil) / DT + GATE_S
        i0 = np.floor(t_idx).astype(np.int64)
        frac = t_idx - i0
        valid = (i0 >= 0) & (i0 < nt - 1)
        i0_safe = np.clip(i0, 0, nt - 2)
        # linear interp + coherent sum
        slice_val = np.zeros_like(t_idx)
        for a in range(ant_xy.shape[0]):
            s0 = ascan_flat[a, i0_safe[:, :, a]]
            s1 = ascan_flat[a, i0_safe[:, :, a] + 1]
            f = frac[:, :, a]
            v_a = (1.0 - f) * s0 + f * s1
            v_a[~valid[:, :, a]] = 0.0
            slice_val[:, :, a] = v_a
        volume[:, :, iz] = slice_val.sum(axis=-1)

    # envelope detection along depth
    for ix in range(NRX):
        for iy in range(NRY):
            volume[ix, iy, :] = np.abs(hilbert(volume[ix, iy, :]))

    mx = volume.max()
    if mx > 1e-12:
        volume /= mx
    return volume.astype(np.float32)
