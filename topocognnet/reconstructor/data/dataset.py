"""Dataset over generated patches (data/patches/<tier>/<sample>/) for the Patch Reconstructor.

Input is the raw A-scan block physics/scan.h5 (16 x 16 x T); targets come from dense/labels.npz.
Strand instance labels are the 3D connected components of the ground-truth skeleton.
"""
from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset

from .rasterize import instance_labels_from_skel
from .weak_weight import (R_REF_DEFAULT, load_or_build_factors,
                          weights_from_factors)

# A-scan time step and early-time gate (1.5 ns, direct wave).
_C = 299_792_458.0
_DX = 0.005
_DT = _DX / (_C * math.sqrt(3))
_GATE_S = int(1.5e-9 / _DT)             # about 155 samples

PIPE_CLASS = 1                          # pipe class id in S_gt


def load_ascan(scan_h5: Path, t_crop: int = 0) -> np.ndarray:
    """Read an A-scan, gate early time and normalize by its max; returns (1, 16, 16, T).

    t_crop > 0 keeps samples [_GATE_S:t_crop] (656, i.e. 6.3 ns, still covers the deepest pipe).
    t_crop = 0 zero-fills the gate and keeps the full length.
    """
    with h5py.File(scan_h5, "r") as f:
        a = f["ascan"][:].astype(np.float32)
    if t_crop and a.shape[-1] > t_crop:
        a = a[:, :, _GATE_S:t_crop]
    else:
        a[:, :, :_GATE_S] = 0.0
    mx = np.abs(a).max()
    if mx > 0:
        a = a / mx
    return a[None]                      # add channel axis


# Input degradation augmentations. They change only the A-scan, never the labels, and none of
# them mimics a clutter type of the test sets. All off by default; AUG is process-wide, so forked
# DataLoader workers inherit it.
AUG = {
    "flips": True,
    "gain_global": True,        # random global gain in [0.8, 1.2]
    "noise_std": 0.02,
    "trace_dropout_p": 0.0,     # zero whole traces (dead channels)
    "trace_gain_jitter": 0.0,   # per-trace gain jitter +-x
    "trace_shift_max": 0,       # per-trace time shift of +-n samples (antenna height)
    "blur_t_sigma": 0.0,        # Gaussian blur along time (narrower band)
    "cutout_p": 0.0,            # probability of zeroing one time-antenna block
    "cutout_frac": 0.15,        # block size as a fraction of each axis
}


def _degrade_input(a: np.ndarray, rng) -> np.ndarray:
    """Per-trace degradation of a [1, ANT_Y, ANT_X, T] A-scan; labels are untouched."""
    ny, nx, nt = a.shape[1], a.shape[2], a.shape[3]
    if AUG["trace_gain_jitter"] > 0:
        g = rng.uniform(1 - AUG["trace_gain_jitter"], 1 + AUG["trace_gain_jitter"], size=(1, ny, nx, 1))
        a = a * g
    if AUG["trace_shift_max"] > 0:
        m = int(AUG["trace_shift_max"])
        sh = rng.integers(-m, m + 1, size=(ny, nx))
        out = np.zeros_like(a)
        for j in range(ny):
            for i in range(nx):
                k = int(sh[j, i])
                if k == 0: out[0, j, i] = a[0, j, i]
                elif k > 0: out[0, j, i, k:] = a[0, j, i, :-k]
                else: out[0, j, i, :k] = a[0, j, i, -k:]
        a = out
    if AUG["blur_t_sigma"] > 0:
        from scipy.ndimage import gaussian_filter1d
        a = gaussian_filter1d(a, AUG["blur_t_sigma"], axis=-1, mode="nearest")
    if AUG["trace_dropout_p"] > 0:
        m = rng.random((1, ny, nx, 1)) >= AUG["trace_dropout_p"]
        a = a * m
    if AUG["cutout_p"] > 0 and rng.random() < AUG["cutout_p"]:
        f = AUG["cutout_frac"]
        dy, dx, dt = max(int(ny * f), 1), max(int(nx * f), 1), max(int(nt * f), 1)
        y0 = int(rng.integers(0, ny - dy + 1)); x0 = int(rng.integers(0, nx - dx + 1)); t0 = int(rng.integers(0, nt - dt + 1))
        a = a.copy(); a[0, y0:y0 + dy, x0:x0 + dx, t0:t0 + dt] = 0.0
    return np.ascontiguousarray(a, dtype=np.float32)


def _augment(s: dict, rng) -> dict:
    """Physically consistent augmentation: x/y flips of input and labels (depth is never flipped),
    plus gain, noise and per-trace degradation. Arrays are copied to drop negative strides."""
    vox = ["S_gt", "L_gt", "skel", "R_gt", "J_gt", "Jt_gt", "M_gt", "inst_gt"]
    if "w_gt" in s:                      # weak-reflection weights are [D,H,W] too
        vox = vox + ["w_gt"]
    # x flip (W axis / ant_x)
    if AUG["flips"] and rng.random() < 0.5:
        s["input"] = s["input"][:, :, ::-1, :].copy()
        for k in vox:
            s[k] = s[k][..., ::-1].copy()
        T = s["T_gt"][:, :, :, ::-1].copy(); T[2] *= -1.0; s["T_gt"] = T
        if "bpa" in s: s["bpa"] = s["bpa"][..., ::-1].copy()
        if "bpa_gt" in s: s["bpa_gt"] = s["bpa_gt"][..., ::-1].copy()
    # y flip (H axis / ant_y)
    if AUG["flips"] and rng.random() < 0.5:
        s["input"] = s["input"][:, ::-1, :, :].copy()
        for k in vox:
            s[k] = s[k][..., ::-1, :].copy()
        T = s["T_gt"][:, :, ::-1, :].copy(); T[1] *= -1.0; s["T_gt"] = T
        if "bpa" in s: s["bpa"] = s["bpa"][..., ::-1, :].copy()
        if "bpa_gt" in s: s["bpa_gt"] = s["bpa_gt"][..., ::-1, :].copy()
    if AUG["gain_global"] and rng.random() < 0.5:
        s["input"] = (s["input"] * rng.uniform(0.8, 1.2)).astype(np.float32)
    if AUG["noise_std"] > 0 and rng.random() < 0.5:
        s["input"] = (s["input"] + rng.normal(0, AUG["noise_std"], s["input"].shape)
                      ).astype(np.float32)
    s["input"] = _degrade_input(s["input"], rng)
    return s


def _split_key(tiers_root: Path, tier: str):
    return sorted(p for p in (tiers_root / tier).iterdir()
                  if p.is_dir() and not p.name.startswith("_")
                  and (p / "physics" / "scan.h5").exists()
                  and (p / "dense" / "labels.npz").exists())


def build_splits(tiers_root: Path, *, tiers: list[str], seed: int = 0,
                 test_per_tier: int = 0, train_cap_per_tier: int = 0):
    """Return (train_dirs, test_dirs).

    Each tier folder holds out test_per_tier samples; train_cap_per_tier > 0 caps each tier's train share.
    """
    if not tiers:
        raise ValueError("pass the tier folders to split (--tiers) or an existing split (--splits-init)")
    rng = np.random.default_rng(seed)
    train: list[Path] = []
    test: list[Path] = []
    for t in tiers:
        d = _split_key(tiers_root, t)
        rng.shuffle(d)
        test += d[:test_per_tier]
        tr = d[test_per_tier:]
        if train_cap_per_tier > 0:
            tr = tr[:train_cap_per_tier]
        train += tr
    rng.shuffle(train)
    return train, test


class AScanTopoDataset(Dataset):
    def __init__(self, sample_dirs, *, train: bool = True,
                 cache: bool = False, use_bpa: bool = False,
                 bpa_source: str = "bpa",
                 bpa_target: bool = False, augment: bool = False,
                 t_crop: int = 0, weak_weight: bool = False,
                 weak_cfg: dict | None = None):
        self.dirs = [Path(d) for d in sample_dirs]
        self.train = train
        self.cache = cache
        self.t_crop = t_crop
        self.use_bpa = use_bpa
        self.bpa_source = bpa_source   # "bpa": imaged volume, "cscan": resampled raw volume
        self.bpa_target = bpa_target    # BPA envelope as a regression target, not an input
        self.augment = augment
        # Optional per-voxel weights for weak reflectors (adds w_gt); geometry factors are
        # cached in <dir>/dense/weakw_v1.npz.
        self.weak_weight = weak_weight
        self.weak_cfg = dict(weak_cfg or {})
        self._c: dict[int, dict] = {}

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, idx: int) -> dict:
        if idx in self._c:
            return self._maybe_aug(self._c[idx])
        d = self.dirs[idx]
        ascan = load_ascan(d / "physics" / "scan.h5", self.t_crop)
        lab = np.load(d / "dense" / "labels.npz")
        S = lab["S_gt"].astype(np.int64)
        skel = lab["skel"].astype(bool)
        # 3D connected components are slow, so instance labels are cached on disk.
        inst_cache = d / "dense" / "inst_gt.npy"
        if inst_cache.exists():
            inst = np.load(inst_cache).astype(np.int64)
        else:
            inst = instance_labels_from_skel(skel, S == PIPE_CLASS)
            try:
                np.save(inst_cache, inst.astype(np.int16))
            except OSError:
                pass
            inst = inst.astype(np.int64)
        sample = {
            "input":  ascan,
            "S_gt":   S,
            "L_gt":   lab["L_gt"].astype(np.float32),
            "skel":   skel,
            "R_gt":   lab["R_gt"].astype(np.float32),
            "T_gt":   lab["T_gt"].astype(np.float32),
            "J_gt":   lab["J_gt"].astype(np.float32),
            "Jt_gt":  lab["Jt_gt"].astype(np.int64),
            "M_gt":   lab["M_gt"].astype(np.int64),
            "inst_gt": inst,
            "meta": {"stem": d.name, "dir": str(d),
                     "spacing": [0.005, 0.005, 0.005],
                     "origin": [0.0, 0.0, 0.0],
                     "shape": list(S.shape)},
        }
        if self.weak_weight:
            mv = float(self.weak_cfg.get("margin_vox", 2.0))
            r_near, ratio_near = load_or_build_factors(
                d, lab, iso_m=float(sample["meta"]["spacing"][0]), margin_vox=mv)
            sample["w_gt"] = weights_from_factors(
                r_near, ratio_near,
                r_ref=float(self.weak_cfg.get("r_ref", R_REF_DEFAULT)),
                p=float(self.weak_cfg.get("p", 1.0)),
                cap_r=float(self.weak_cfg.get("cap_r", 4.0)),
                lam=float(self.weak_cfg.get("lam", 3.0)),
                ratio_thresh=float(self.weak_cfg.get("ratio_thresh", 1.5)),
                w_cap=float(self.weak_cfg.get("w_cap", 8.0)))
        if self.use_bpa and self.bpa_source == "cscan":
            # Raw C-scan volume: max-normalized and trilinearly resampled to the label grid
            import torch as _t
            a0 = sample["input"][0] if sample["input"].ndim == 4 else sample["input"]
            t = _t.from_numpy(np.ascontiguousarray(a0)).float()
            t = t / t.abs().max().clamp_min(1e-6)
            v = _t.nn.functional.interpolate(
                t.permute(2, 0, 1)[None, None], size=(48, 64, 64),
                mode="trilinear", align_corners=False)[0]
            sample["bpa"] = v.numpy()
        elif self.use_bpa:
            bpa_path = d / "dense" / "bpa.npy"
            if bpa_path.exists():
                sample["bpa"] = np.load(bpa_path).astype(np.float32)[None]  # (1,48,64,64)
            else:
                sample["bpa"] = np.zeros((1, *S.shape), dtype=np.float32)
        if self.bpa_target:
            bp = d / "dense" / "bpa.npy"
            if bp.exists():
                v = np.load(bp).astype(np.float32)
                v /= max(float(v.max()), 1e-6)          # per-sample normalization to [0, 1]
                sample["bpa_gt"] = v[None]              # (1,48,64,64)
            else:
                # A few samples lack bpa.npy: use zeros (skipped by the loss) so that
                # collated batches keep the same keys.
                sample["bpa_gt"] = np.zeros((1, *S.shape), dtype=np.float32)
        if self.cache:
            self._c[idx] = sample
        return self._maybe_aug(sample)

    def _maybe_aug(self, sample: dict) -> dict:
        """Augment a shallow copy so the cached sample stays untouched."""
        if self.train and self.augment:
            return _augment(dict(sample), np.random.default_rng())
        return sample
