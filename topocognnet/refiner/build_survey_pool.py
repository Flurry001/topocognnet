"""Build Graph Refiner training pairs (sliding-window skeleton graph, GT) from survey maps.

Items use the synthetic pool fields: noisy = sliding-window graph (<map>_skelgraph.json),
clean = [(GT polyline, mean radius)], info["erased"] = GT runs more than 6 cm from the prediction
(interior runs kind="gap", runs at an edge end kind="gap_end"), severity=1.0, mode="survey".

Usage:
  python -m topocognnet.refiner.build_survey_pool --sw runs/sw/reconstructor/train/attr \
      --out runs/survey_pairs.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

R_CAP = 0.06
STEP = 0.005


def _dense(polys):
    o = []
    for p in polys:
        p = np.asarray(p, float)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        for i, L in enumerate(seg):
            n = max(int(L / STEP), 1)
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            o.append(p[i] + t * (p[i + 1] - p[i]))
    return np.concatenate(o) if o else np.zeros((0, 3))


def _erased_runs(gt_edges, pred_pts_tree):
    """Per GT edge, return the contiguous runs that the prediction does not cover."""
    out = []
    for e in gt_edges:
        pl = np.asarray(e["polyline"], float)
        if len(pl) < 2:
            continue
        seg = np.linalg.norm(np.diff(pl, axis=0), axis=1)
        pts, dist_ok = [], []
        for i, L in enumerate(seg):
            n = max(int(L / 0.01), 1)
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            pts.append(pl[i] + t * (pl[i + 1] - pl[i]))
        pts = np.concatenate(pts)
        if pred_pts_tree is None:
            miss = np.ones(len(pts), bool)
        else:
            miss = pred_pts_tree.query(pts)[0] > R_CAP
        i = 0
        while i < len(miss):
            if not miss[i]:
                i += 1
                continue
            j = i
            while j < len(miss) and miss[j]:
                j += 1
            run = pts[i:j]
            L = float(np.sum(np.linalg.norm(np.diff(run, axis=0), axis=1))) if len(run) > 1 else 0.0
            if L >= 0.03:
                at_end = (i == 0) or (j == len(miss))
                out.append({"kind": ("gap_end" if at_end else "gap"),
                            "pts": run[::2].tolist()})
            i = j
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sw", type=Path, default=Path("runs/sw/reconstructor/train/attr"))
    ap.add_argument("--maps-root", type=Path, default=Path("data/maps"))
    ap.add_argument("--out", default="runs/survey_pairs.pkl")
    args = ap.parse_args()

    maps = [f"map_env1_{i:03d}" for i in range(20)]
    import os as _os
    _m2 = int(_os.environ.get("SURVEY_ENV2_MAX", "160"))
    maps += [f"map_env2_{i:03d}" for i in range(_m2)]
    VAL = set([f"map_env1_{i:03d}" for i in (18, 19)]
              + [f"map_env2_{i:03d}" for i in range(52, 60)])   # 2 light + 8 medium
    train, val = [], []
    for M in maps:
        sk = args.sw / f"{M}_skelgraph.json"
        if not sk.exists():
            print("no sliding-window graph, skipping:", M)
            continue
        noisy = json.loads(sk.read_text())
        gt = json.loads((args.maps_root / M / "gt_graph.json").read_text())
        clean = []
        for e in gt["edges"]:
            pl = np.asarray(e["polyline"], float)
            if len(pl) < 2:
                continue
            rp = e.get("radius_profile") or []
            clean.append((pl, float(np.mean(rp)) if rp else 0.04))
        pred_pts = _dense([e["polyline"] for e in noisy["edges"]])
        tree = cKDTree(pred_pts) if len(pred_pts) else None
        item = {"noisy": noisy, "clean": clean, "n_arms": len(clean),
                "severity": 1.0, "mode": "survey",
                "info": {"erased": _erased_runs(gt["edges"], tree)},
                "map": M}
        (val if M in VAL else train).append(item)
        print(M, "erased runs:", len(item["info"]["erased"]), flush=True)
    with open(args.out, "wb") as f:
        pickle.dump({"train": train, "val": val, "version": 2}, f)
    print(f"survey pairs: train={len(train)} val={len(val)} -> {args.out}")


if __name__ == "__main__":
    main()
