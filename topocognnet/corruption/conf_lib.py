"""Confidence library for the Corruption Injector (built by conf_calibrate.py).

Observed per-edge (confidence, p_low) samples bucketed by label x depth bin x length bin, so synthetic
edges carry confidences distributed like observed ones. Sparse buckets fall back to coarser ones.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DEPTH_EDGES = np.array([0.0, 0.06, 0.12, 0.18, 0.25])
LEN_EDGES = np.array([0.0, 0.10, 0.40, np.inf])
LABELS = ("true", "partial", "false")
MIN_BUCKET = 8
DEFAULT_LIB = Path(__file__).resolve().parents[2] / "checkpoints" / "corruption" / "conf_lib.npz"
MATCH_TOL = 0.03       # m; a dense point within this distance of GT counts toward gt_frac
DENSE_STEP = 0.005


def label_of(gt_frac: float) -> str:
    return "true" if gt_frac >= 0.9 else ("partial" if gt_frac >= 0.3 else "false")


def depth_bin(z: float) -> int:
    return int(np.clip(np.searchsorted(DEPTH_EDGES, z, side="right") - 1, 0, len(DEPTH_EDGES) - 2))


def len_bin(L: float) -> int:
    return int(np.clip(np.searchsorted(LEN_EDGES, L, side="right") - 1, 0, len(LEN_EDGES) - 2))


def densify(pl, step: float = DENSE_STEP) -> np.ndarray:
    """Densify each segment at `step` spacing, excluding segment end points."""
    p = np.asarray(pl, float)
    if len(p) < 2:
        return p.reshape(-1, 3)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    o = []
    for i, L in enumerate(seg):
        n = max(int(L / step), 1)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        o.append(p[i] + t * (p[i + 1] - p[i]))
    return np.concatenate(o) if o else np.zeros((0, 3))


def edge_geom(pl):
    """(length, depth_mean, dense_pts)"""
    p = np.asarray(pl, float)
    d = densify(p)
    L = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) > 1 else 0.0
    z = float(d[:, 0].mean()) if len(d) else float(p[:, 0].mean())
    return L, z, d


class ConfLib:
    """Bucketed sampler; `sample(label, z, L, rng, d_cond=None)` returns (confidence, p_low).

    d_cond (rms offset from GT, m) restricts the draw to bucket entries with the closest d_mean.
    """

    def __init__(self, path: str | Path):
        p = np.load(path, allow_pickle=True)
        self.conf = p["conf"].astype(float); self.p_low = p["p_low"].astype(float)
        self.d_mean = p["d_mean"].astype(float)
        self.label_id = p["label_id"].astype(int)
        self.depth_bin = p["depth_bin"].astype(int); self.len_bin = p["len_bin"].astype(int)
        self.min_bucket = int(p["min_bucket"]) if "min_bucket" in p else MIN_BUCKET
        self.false_depth_weight = (p["false_depth_weight"].astype(float)
                                   if "false_depth_weight" in p else np.ones(4))
        self.false_rate_by_depth = (p["false_rate_by_depth"].astype(float)
                                    if "false_rate_by_depth" in p else None)
        self.n = len(self.conf)
        self._cache: dict = {}

    def _idx(self, li: int, db: int, lb: int) -> np.ndarray:
        key = (li, db, lb)
        if key in self._cache:
            return self._cache[key]
        lab = self.label_id == li
        cands = [
            lab & (self.depth_bin == db) & (self.len_bin == lb),
            lab & (self.depth_bin == db),
            lab & (np.abs(self.depth_bin - db) <= 1),
            lab,
            np.ones(self.n, bool),
        ]
        for m in cands:
            if m.sum() >= self.min_bucket:
                idx = np.flatnonzero(m); break
        else:
            idx = np.flatnonzero(cands[-1])
        self._cache[key] = idx
        return idx

    def sample(self, label: str, z: float, L: float, rng: np.random.Generator,
               d_cond: float | None = None, k_frac: float = 0.2, k_min: int = 8):
        li = LABELS.index(label)
        idx = self._idx(li, depth_bin(z), len_bin(L))
        if d_cond is not None and len(idx) > k_min:
            k = max(k_min, int(round(k_frac * len(idx))))
            order = np.argsort(np.abs(self.d_mean[idx] - float(d_cond)), kind="stable")
            idx = idx[order[:k]]
        j = int(idx[rng.integers(len(idx))])
        c, pl = float(self.conf[j]), float(self.p_low[j])
        return c, min(pl, c)


_WARNED = {"v": False}
_LIB: dict = {}


def load_conf_lib(path: str | Path | None = None) -> ConfLib | None:
    """Load from $CORR_CONF_LIB, else `path`, else the default; None (warned once) if missing."""
    p = Path(os.environ.get("CORR_CONF_LIB") or path or DEFAULT_LIB)
    key = str(p)
    if key in _LIB:
        return _LIB[key]
    if not p.exists():
        if not _WARNED["v"]:
            print(f"[conf_lib] warning: confidence library not found {p}; falling back to class-code confidence", flush=True)
            _WARNED["v"] = True
        _LIB[key] = None
        return None
    _LIB[key] = ConfLib(p)
    return _LIB[key]
