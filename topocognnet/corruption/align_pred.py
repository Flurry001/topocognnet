"""Align Patch Reconstructor predictions to GT pipes into a per-pipe deviation training set.

Each GT pipe is resampled to N_PTS points; targets are the Frenet-frame offset, radius error and
visibility of the prediction, conditioned on GT-only geometry (Corruption Injector training data).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy.spatial import cKDTree

from .features import _occlusion_of_points

N_PTS = 24          # arc-length resampling per pipe
R_CAP = 0.06        # m; farther than this from any prediction counts as a break
_PRED_STEP = 0.005  # m; densify step for predicted polylines


def _resample(poly: np.ndarray, n: int) -> np.ndarray:
    """Resample a polyline to n points equally spaced by arc length."""
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return np.repeat(poly[:1], n, axis=0)
    u = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(u, s, poly[:, k]) for k in range(3)], axis=1)


def _frenet(pts: np.ndarray) -> np.ndarray:
    """Per-point orthonormal frame [t, n, b] (3x3) along the pipe (z,y,x coords)."""
    t = np.gradient(pts, axis=0)
    t /= (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    up = np.array([1.0, 0.0, 0.0])          # depth axis as reference "up"
    n = up[None] - (t * (t @ up)[:, None])
    bad = np.linalg.norm(n, axis=1) < 1e-6
    n[bad] = np.array([0.0, 1.0, 0.0])
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    b = np.cross(t, n)
    return np.stack([t, n, b], axis=1)      # [N,3,3]


def _densify(poly: np.ndarray, radii: list[float]):
    """Densify a pred polyline to ~5mm spacing, carrying radius; returns (pts, rad)."""
    out_p, out_r = [], []
    r = radii if len(radii) == len(poly) else [radii[0] if radii else 0.02] * len(poly)
    for i in range(len(poly) - 1):
        a, b = poly[i], poly[i + 1]
        L = np.linalg.norm(b - a)
        k = max(int(L / _PRED_STEP), 1)
        for j in range(k):
            f = j / k
            out_p.append(a + f * (b - a)); out_r.append(r[i] + f * (r[i + 1] - r[i]))
    out_p.append(poly[-1]); out_r.append(r[-1])
    return np.array(out_p), np.array(out_r)


def _gt_path(sample: str) -> str:
    tier = "_".join(sample.split("_")[:-1])
    return f"data/patches/{tier}/{sample}/graphs/core_observed.graph.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--archive", default="runs/corruption/capture")
    ap.add_argument("--out", default="runs/corruption/pipe_dev.npz")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.archive, "*/comparison.json")))
    if args.limit:
        files = files[: args.limit]

    C, DP, DR, VIS = [], [], [], []          # conditioning, Frenet disp, radius err, visibility
    for f in files:
        sample = os.path.basename(os.path.dirname(f))
        gtf = _gt_path(sample)
        if not os.path.exists(gtf):
            continue
        g = json.loads(open(gtf).read()); cmp = json.loads(open(f).read())
        if not g["edges"]:
            continue
        pp, pr = [], []
        for e in cmp.get("pred_edges", []):
            pl = np.array(e["polyline"], float)
            if len(pl) < 2:
                continue
            dp, dr = _densify(pl, e.get("radius_profile") or [])
            pp.append(dp); pr.append(dr)
        if not pp:
            continue
        pred_pts = np.concatenate(pp); pred_rad = np.concatenate(pr)
        tree = cKDTree(pred_pts)
        gt_polys = [np.asarray(e.get("polyline") or [], float) for e in g["edges"]]

        for ei, e in enumerate(g["edges"]):
            poly = gt_polys[ei]
            if len(poly) < 2:
                continue
            gpts = _resample(poly, N_PTS)
            frames = _frenet(gpts)
            gt_r = float(np.mean(e.get("radius_profile") or [0.02]))
            d, idx = tree.query(gpts)
            vis = (d < R_CAP).astype(np.float32)
            disp_world = pred_pts[idx] - gpts              # [N,3] world
            disp_f = np.einsum("nij,nj->ni", frames, disp_world)
            dr = pred_rad[idx] - gt_r
            occ = _occlusion_of_points(gpts, gt_polys, ei)
            dens = 0
            mid = gpts[len(gpts) // 2]
            for q in gt_polys:
                if q.size and np.any((np.abs(q[:, 1] - mid[1]) < 0.12) & (np.abs(q[:, 2] - mid[2]) < 0.12)):
                    dens += 1
            # per-point conditioning: depth, gt_radius, occlusion, density, |curvature|
            curv = np.linalg.norm(np.gradient(np.gradient(gpts, axis=0), axis=0), axis=1)
            cond = np.stack([gpts[:, 0], np.full(N_PTS, gt_r), np.full(N_PTS, occ),
                             np.full(N_PTS, float(dens)), curv], axis=1)
            C.append(cond.astype(np.float32)); DP.append(disp_f.astype(np.float32))
            DR.append(dr.astype(np.float32)); VIS.append(vis)

    C = np.array(C); DP = np.array(DP); DR = np.array(DR); VIS = np.array(VIS)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, cond=C, disp_frenet=DP, dradius=DR, visible=VIS,
                        cond_feat=np.array(["depth", "gt_radius", "occlusion", "density", "curvature"]),
                        disp_axes=np.array(["tangent", "normal", "binormal"]))
    seen = VIS > 0.5
    print(f"[align] pipes={len(C)}  points={C.size // 5}")
    print(f"  per-point visibility (Patch Reconstructor traced here) = {VIS.mean():.3f}  -> break/miss rate = {1 - VIS.mean():.3f}")
    if seen.any():
        dcross = np.linalg.norm(DP[..., 1:][seen], axis=-1) * 1000
        dalong = np.abs(DP[..., 0][seen]) * 1000
        print(f"  centerline dev (visible): cross med={np.median(dcross):.1f}mm p90={np.percentile(dcross,90):.1f}mm | "
              f"along med={np.median(dalong):.1f}mm")
        print(f"  radius error (visible): med={np.median(np.abs(DR[seen]))*1000:.1f}mm p90={np.percentile(np.abs(DR[seen]),90)*1000:.1f}mm")
    print(f"  -> {args.out}")


if __name__ == "__main__":
    main()
