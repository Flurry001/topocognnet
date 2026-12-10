"""Build a Graph Refiner training pool by running the Corruption Injector on whole clean maps.

Severity is drawn per sample from U[0.7, 1.5]. Each item keeps severity, mode and info (erased runs,
break ends, islands) for gap weighting, loss masks and endpoint labels. About 15% of samples are
gap-rich (5x gap rate, visible islands inside gaps) and 10% ghost-rich (3x ghost rate).

  python -m topocognnet.refiner.gen_cache_v2 --out runs/pool_v2.pkl --jobs 24
"""
from __future__ import annotations

import argparse
import dataclasses
import pickle

import numpy as np
from joblib import Parallel, delayed

from .pipe_refine import segments, make_curriculum

import os as _os
CKPT = _os.environ.get("CORR_CKPT", "checkpoints/corruption_injector/edge_diffusion.pt")
import os
PARAMS = os.environ.get("CORR_PARAMS", "checkpoints/corruption_injector/params")

_CORR = {}


def _corr():
    from topocognnet.corruption.edge_corruptor import EdgeCorruptor
    if "c" not in _CORR:
        # The diffusion model is small; GEN_TORCH_THREADS=1 with many --jobs gives the best throughput.
        _t = os.environ.get("GEN_TORCH_THREADS")
        if _t:
            try:
                import torch
                torch.set_num_threads(int(_t)); torch.set_num_interop_threads(1)
            except Exception:
                pass
        _CORR["c"] = EdgeCorruptor(CKPT, params_dir=PARAMS, seed=0)
    return _CORR["c"]


_FR = None
def _fix_false_radius(g, rng):
    """Resample false-edge and ghost radii from the radius distribution of observed false edges.

    A constant injected radius would let the network learn the shortcut "radius == 0.04 means false".
    """
    global _FR
    if _FR is None:
        import numpy as _np
        # must be the same library the Corruption Injector uses (CORR_CONF_LIB overrides the default)
        import os as __os
        from topocognnet.corruption.conf_lib import DEFAULT_LIB
        _p = __os.environ.get("CORR_CONF_LIB") or DEFAULT_LIB
        print("[gen_cache_v2] false_radius library =", _p, flush=True)
        d = _np.load(_p, allow_pickle=True)
        _FR = (_np.asarray(d["false_radius"], float), _np.asarray(d["false_radius_vstd"], float)) \
            if "false_radius" in d else (None, None)
    fr, fstd = _FR
    if fr is None:
        return g
    import numpy as _np
    for e in g.get("edges", []):
        if not (e.get("spurious") or e.get("ghost") or e.get("spurious_long")):
            continue
        m = len(e.get("polyline") or [])
        if m < 2:
            continue
        base = float(rng.choice(fr)); sd = float(rng.choice(fstd))
        e["radius_profile"] = _np.clip(base + rng.normal(0, sd, m), 0.008, 0.08).astype(float).tolist()
    return g


def _one(seed, level, mode):
    corr = _corr()
    corr.rng = np.random.default_rng(seed)
    rng = np.random.default_rng(seed + 77)
    if level == 0:
        from topocognnet.procedural.map_generator import GrammarMapGenerator
        g = GrammarMapGenerator(4.0).generate(f"gm_{seed}", seed=seed)
    else:
        g = make_curriculum(seed, level)
    gd = dataclasses.asdict(g)
    sev = float(rng.uniform(0.7, 1.5))
    # enriched modes change only injection rates; keep these items out of conformal calibration
    saved = (corr.gap_rate, corr.gap_island_p, corr.ghost_p)
    if mode == "gap":
        corr.gap_rate, corr.gap_island_p = corr.gap_rate * 5.0, 0.6
    elif mode == "ghost":
        corr.ghost_p = min(1.0, corr.ghost_p * 3.0)
    try:
        noisy, info = corr.corrupt(gd, severity=sev)
    finally:
        corr.gap_rate, corr.gap_island_p, corr.ghost_p = saved
    noisy = _fix_false_radius(noisy, rng)
    if len(segments(noisy)) < 4:
        return None
    clean = [(np.asarray(e.polyline, float), float(np.mean(e.radius_profile))) for e in g.edges]
    return {"noisy": noisy, "clean": clean, "n_arms": len(g.edges),
            "severity": sev, "mode": mode, "info": info}


def build(n, level, seed0, jobs):
    modes = ["plain"] * n
    rng = np.random.default_rng(seed0)
    for k in range(n):                       # ~15% gap-rich, ~10% ghost-rich
        u = rng.random()
        if u < 0.15:
            modes[k] = "gap"
        elif u < 0.25:
            modes[k] = "ghost"
    out = Parallel(n_jobs=jobs, batch_size=4)(
        delayed(_one)(seed0 + k, level, modes[k]) for k in range(n))
    return [r for r in out if r is not None]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", default="0:1200,2:2000,3:2000,4:2000",
                    help="comma-separated level:count")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--out", default="runs/pool_v2.pkl")
    args = ap.parse_args()

    train, val = [], []
    for part in args.spec.split(","):
        lv, n = part.split(":")
        lv, n = int(lv), int(n)
        nv = max(10, int(n * args.val_frac))
        print(f"level {lv}: train {n} + val {nv}", flush=True)
        train += build(n, lv, 10000 + lv * 100000, args.jobs)
        val += build(nv, lv, 900000 + lv * 100000, args.jobs)
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({"train": train, "val": val, "version": 2}, f)
    n_gap = sum(1 for r in train if r["mode"] == "gap")
    n_gh = sum(1 for r in train if r["mode"] == "ghost")
    print(f"saved train={len(train)} (gap-rich {n_gap}, ghost-rich {n_gh}) "
          f"val={len(val)} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
