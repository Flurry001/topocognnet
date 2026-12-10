"""Attribute a skeleton graph from an occupancy field alone, for models without extra heads (e.g. 3DInvNet).
Confidence, p_low, length and depth are sampled as in skel_attr; the radius comes from the cross-section
thickness of the occupied blob (median error about 4.9 mm versus 1.8 mm for the radius head).

Usage:
  python topocognnet/reconstructor/tools/field_attr.py --occ <dir> --name 3dinvnet \
      --out <dir> map_env3_000 ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

VOX = 0.005
R_CLIP = (0.008, 0.08)
STEP = 0.005


def _densify(P: np.ndarray, step: float = STEP) -> np.ndarray:
    out = []
    for i in range(len(P) - 1):
        n = max(int(np.linalg.norm(P[i + 1] - P[i]) / step), 1)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(P[i] + t * (P[i + 1] - P[i]))
    out.append(P[-1:][None].reshape(1, -1))
    return np.concatenate(out) if out else P


def radius_from_thickness(occ: np.ndarray, dp: np.ndarray, thr: float = 0.5,
                          half: int = 14) -> float:
    """Median equivalent cross-section radius along the polyline. occ is (48,H,W)."""
    Z, H, W = occ.shape
    rs = []
    for k in range(0, len(dp), max(len(dp) // 40, 1)):
        c = np.clip((dp[k] / VOX).astype(int), 0, [Z - 1, H - 1, W - 1])
        z0, z1 = max(c[0] - 6, 0), min(c[0] + 7, Z)
        y0, y1 = max(c[1] - half, 0), min(c[1] + half + 1, H)
        x0, x1 = max(c[2] - half, 0), min(c[2] + half + 1, W)
        sub = occ[z0:z1, y0:y1, x0:x1] > thr
        if not sub.any():
            continue
        lab, n = label(sub)
        if n == 0:
            continue
        me = lab[c[0] - z0, c[1] - y0, c[2] - x0]      # blob that contains the sample point
        if me == 0:
            me = np.bincount(lab.ravel())[1:].argmax() + 1
        blob = (lab == me)
        # cross-section area = voxel count / extent along the pipe axis
        axis_len = max(blob.any(axis=(0, 1)).sum(), blob.any(axis=(0, 2)).sum(), 1)
        area = blob.sum() / axis_len
        rs.append(np.sqrt(area / np.pi) * VOX)
    return float(np.clip(np.median(rs), *R_CLIP)) if rs else 0.02


def attribute_graph(g: dict, occ: np.ndarray) -> dict:
    Z, H, W = occ.shape
    for e in g.get("edges", []):
        pl = np.asarray(e.get("polyline") or [], float)
        if len(pl) < 2:
            continue
        dp = _densify(pl)
        i = np.clip((dp / VOX).astype(int), 0, [Z - 1, H - 1, W - 1])
        v = occ[i[:, 0], i[:, 1], i[:, 2]].astype(float)
        e["confidence"] = float(v.mean())
        e["p_low"] = float(np.percentile(v, 10))
        e["length"] = float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum())
        e["depth_profile"] = [float(p[0]) for p in pl]
        e["radius_profile"] = [radius_from_thickness(occ, dp)] * len(pl)
        e["n_obs"] = float("nan")       # no window statistics for a plain occupancy field
        e["disagree"] = float("nan")
        e["attr_source"] = "field"
    for n in g.get("nodes", []):
        p = np.asarray(n.get("pos") or n.get("coord"), float)
        c = np.clip((p / VOX).astype(int), 0, [Z - 1, H - 1, W - 1])
        n["confidence"] = float(occ[c[0], c[1], c[2]])
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--occ", type=Path, required=True, help="directory with <map>_<name>_swocc.npz")
    ap.add_argument("--name", default="3dinvnet")
    ap.add_argument("--src", type=Path, default=None, help="skeleton graph directory; if omitted, skeletonize the field here")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("maps", nargs="+")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for M in a.maps:
        f = a.occ / f"{M}_{a.name}_swocc.npz"
        if not f.exists():
            print("missing", f, flush=True); continue
        occ = np.load(f)["occ"].astype(np.float32)[:, :800, :800]
        if a.src is not None:
            g = json.loads((a.src / f"{M}_skelgraph.json").read_text())
        else:
            from topocognnet.reconstructor.engine.eval_battery import skeleton_graph
            from scipy.ndimage import binary_dilation
            nodes, edges = skeleton_graph(binary_dilation(occ > 0.5, iterations=1))
            g = {"nodes": [{"id": n.id, "pos": list(n.coord), "node_kind": n.type} for n in nodes],
                 "edges": [{"id": i, "u": e["u"], "v": e["v"],
                            "polyline": [list(p) for p in e["polyline"]],
                            "radius_profile": [0.04], "exists": True}
                           for i, e in enumerate(edges)]}
        g = attribute_graph(g, occ)
        (a.out / f"{M}_skelgraph.json").write_text(json.dumps(g))
        print(f"done {M} {len(g['edges'])} edges", flush=True)


if __name__ == "__main__":
    main()
