"""Measure the six field statistics that field_corrupt must match on the fused fields of one
Patch Reconstructor backbone, and compare them with corrupt_field under the current DEFAULTS.

  python -m topocognnet.refiner.field_calibrate --occ runs/sw_inv3d [--n 8]

Only the calibration maps (map_env1_012-019, map_env2_045-059) are used; no test map enters.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, label

from .field_corrupt import NZ, NL, DEFAULTS, corrupt_field, ideal_field_from_clean

KEYS = [("in_P", "mean P in pipe"), ("miss", "miss rate in pipe"), ("fa_rate", "false alarm rate"),
        ("fa_blocks", "FA blobs per map"), ("fa_vol_med", "median FA blob volume"), ("ring_P", "mean P on ring")]


def tune(cleans, target, cfg, rng, rounds=6):
    """Coordinate-wise tuning: each statistic is driven by one roughly independent knob,
    corrected by a damped ratio (miss: hole_deep_p/hole_n, fa_blocks, fa_vol_med: fa_vol,
    ring_P: blur_sigma, in_P: in_mean)."""
    cfg = dict(cfg)
    for it in range(rounds):
        got = _mean([stats(corrupt_field(c, rng, 1.0, cfg), c) for c in cleans])
        print(f"  [round {it}] " + "  ".join(f"{k}={got[k]:.4f}" for k, _ in KEYS), flush=True)

        def ratio(k):                                  # target/actual, damped by 0.6 to avoid oscillation
            return float(np.clip((target[k] / max(got[k], 1e-9)) ** 0.6, 0.4, 2.5))

        r = ratio("miss")                              # only deep holes cross the threshold, so tune their share first
        cfg["hole_deep_p"] = float(np.clip(cfg["hole_deep_p"] * r, 0.05, 0.95))
        if cfg["hole_deep_p"] > 0.9 or cfg["hole_deep_p"] < 0.1:   # saturated: change the hole count
            n0, n1 = cfg["hole_n"]
            cfg["hole_n"] = (max(int(round(n0 * r)), 1), max(int(round(n1 * r)), 2))
        b0, b1 = cfg["fa_blocks"]; r = ratio("fa_blocks")
        cfg["fa_blocks"] = (max(int(round(b0 * r)), 2), max(int(round(b1 * r)), 4))
        if not cfg.get("fa_vol_lib"):                  # volumes come from the library when one is given
            v0, v1 = cfg["fa_vol"]; r = ratio("fa_vol_med")
            cfg["fa_vol"] = (max(round(v0 * r, 1), 2.0), max(round(v1 * r, 1), 6.0))
        cfg["blur_sigma"] = float(np.clip(cfg["blur_sigma"] * ratio("ring_P"), 0.2, 4.0))
        cfg["in_mean"] = float(np.clip(cfg["in_mean"] * ratio("in_P"), 0.5, 1.0))
    return cfg


def _mean(rows):
    return {k: float(np.nanmean([r[k] for r in rows])) for k, _ in KEYS}

CALIB_MAPS = [f"map_env1_{i:03d}" for i in range(12, 20)] + [f"map_env2_{i:03d}" for i in range(45, 60)]


def load_fused(occ_dir: str, M: str) -> np.ndarray:
    c = sorted(glob.glob(f"{occ_dir}/{M}_*_swocc.npz"))
    if not c:
        raise FileNotFoundError(f"{occ_dir}/{M}")
    occ = np.load(c[0])["occ"].astype(np.float32)[:, :NL, :NL]
    return occ.reshape(NZ, 2, NL, NL).max(1)


def gt_field(M: str) -> np.ndarray:
    g = json.loads(Path(f"data/maps/{M}/gt_graph.json").read_text())
    edges = [(np.asarray(e["polyline"], float),
              float(np.mean(e.get("radius_profile") or [0.02])))
             for e in g["edges"] if str(e.get("exists", "True")) != "False"]
    return ideal_field_from_clean(edges)


def stats(f: np.ndarray, clean: np.ndarray) -> dict:
    tube = clean > 0.5
    out = ~binary_dilation(tube, iterations=3)                 # outside the pipe, with a 3-voxel buffer
    ring = binary_dilation(tube, iterations=3) & ~binary_dilation(tube, iterations=1)
    fa = (f > 0.5) & out
    lab, n = label(fa)
    vols = np.bincount(lab.ravel())[1:] if n else np.array([0])
    return dict(in_P=float(f[tube].mean()) if tube.any() else np.nan,
                miss=float((f[tube] < 0.5).mean()) if tube.any() else np.nan,
                fa_rate=float(fa.sum() / max(out.sum(), 1)),
                fa_blocks=int(n),
                fa_vol_med=float(np.median(vols)) if n else 0.0,
                ring_P=float(f[ring].mean()) if ring.any() else np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--occ", required=True)
    ap.add_argument("--n", type=int, default=8, help="number of calibration maps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tune", type=Path, help="auto-tune and write the cfg to this JSON")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--vol-lib", help="empirical false alarm blob volumes (.npy)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    maps = CALIB_MAPS[:a.n]

    R, S, cleans = [], [], []
    for M in maps:
        clean = gt_field(M)
        cleans.append(clean)
        R.append(stats(load_fused(a.occ, M), clean))
        S.append(stats(corrupt_field(clean, rng, severity=1.0), clean))
        print(f"  {M} done", flush=True)

    if a.tune:
        import json as _j
        tgt = _mean(R)
        base = dict(DEFAULTS, fa_vol_lib=a.vol_lib) if a.vol_lib else DEFAULTS
        print("\n=== auto-tuning ===")
        cfg = tune(cleans, tgt, base, rng, a.rounds)
        S = [stats(corrupt_field(c, rng, 1.0, cfg), c) for c in cleans]
        a.tune.write_text(_j.dumps({k: (list(v) if isinstance(v, tuple) else v)
                                    for k, v in cfg.items()}, indent=1))
        print(f"cfg written to {a.tune}\n{cfg}")

    def agg(rows, k):
        return float(np.nanmean([r[k] for r in rows]))

    print(f"\n=== {a.occ}  (first {len(maps)} calibration maps) ===")
    print(f"{'statistic':<22}{'fused field':>12}{'corrupt out':>14}{'rel diff':>10}")
    for k, name in KEYS:
        r, s = agg(R, k), agg(S, k)
        d = (s - r) / max(abs(r), 1e-9)
        flag = "" if abs(d) < 0.30 else "   <-- over 30%"
        print(f"{name:<22}{r:>12.4f}{s:>14.4f}{d:>+9.1%}{flag}")
    print(f"\ncurrent DEFAULTS: {DEFAULTS}")


if __name__ == "__main__":
    main()
