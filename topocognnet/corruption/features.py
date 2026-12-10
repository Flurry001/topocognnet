"""GT-only geometric features for the Corruption Injector.

Only the clean GT graph is available when Graph Refiner training maps are built, so no
Patch Reconstructor output is used. Depth, shadowing and density act as signal-quality proxies.
"""
from __future__ import annotations

import numpy as np

NODE_KINDS = ["ENDPOINT", "JUNCTION", "STRUCTURE_PORT", "BOUNDARY"]
NODE_FEAT = (["degree", "depth", "radius", "n_incident",
              "local_edge_density", "occlusion", "frontier"]
             + [f"kind_{k}" for k in NODE_KINDS])
EDGE_FEAT = ["length", "depth_mean", "depth_min", "depth_max", "radius_mean",
             "curvature", "occlusion", "local_density", "frontier", "n_endpoints_bd"]

_OCC_XY_M = 0.03      # m; xy distance at which two pipes overlap in plan view
_OCC_DZ_M = 0.03      # m; depth gap needed for the upper pipe to shadow the lower one


def _polys(graph: dict):
    return [np.asarray(e.get("polyline") or [], dtype=np.float64) for e in graph["edges"]]


def _occlusion_of_points(pts: np.ndarray, all_polys, self_idx: int) -> float:
    """Fraction of pts [K,3] (z,y,x) covered in xy by a shallower pipe."""
    if pts.size == 0:
        return 0.0
    shadowed = 0
    for p in pts:
        z, y, x = p
        hit = False
        for j, q in enumerate(all_polys):
            if j == self_idx or q.size == 0:
                continue
            dxy = np.abs(q[:, 1:] - np.array([y, x]))
            near = (dxy[:, 0] <= _OCC_XY_M) & (dxy[:, 1] <= _OCC_XY_M)
            if np.any(near & (q[:, 0] <= z - _OCC_DZ_M)):
                hit = True
                break
        shadowed += int(hit)
    return shadowed / len(pts)


def node_features(graph: dict) -> tuple[np.ndarray, list[int]]:
    """Return (X [N, F], gt_ids)."""
    polys = _polys(graph)
    xyz = np.array([n["pos"] for n in graph["nodes"]], dtype=np.float64) if graph["nodes"] else np.zeros((0, 3))
    rows, ids = [], []
    for i, n in enumerate(graph["nodes"]):
        pos = np.array(n["pos"], dtype=np.float64)
        deg = float(n.get("degree", 0))
        depth = float(n.get("depth", pos[0]))
        radius = float(n.get("radius_at_node", 0.02))
        n_inc = float(len(n.get("incident_dirs", []) or []))
        # local density: edges with a point within 12 cm in xy
        dens = 0
        for q in polys:
            if q.size and np.any((np.abs(q[:, 1] - pos[1]) < 0.12) & (np.abs(q[:, 2] - pos[2]) < 0.12)):
                dens += 1
        occ = _occlusion_of_points(pos[None], polys, -1)
        frontier = float(bool(n.get("frontier", False)))
        kind = n.get("node_kind", "ENDPOINT")
        kind_oh = [1.0 if kind == k else 0.0 for k in NODE_KINDS]
        rows.append([deg, depth, radius, n_inc, float(dens), occ, frontier] + kind_oh)
        ids.append(int(n["id"]))
    return (np.array(rows, dtype=np.float32) if rows else np.zeros((0, len(NODE_FEAT)), np.float32)), ids


def edge_features(graph: dict) -> tuple[np.ndarray, list]:
    """Return (X [E, F], edge_keys); edge_key is the sorted (u_idx, v_idx) in GT node index space."""
    polys = _polys(graph)
    id_to_idx = {n["id"]: i for i, n in enumerate(graph["nodes"])}
    frontier_ids = {n["id"] for n in graph["nodes"] if n.get("frontier")}
    rows, keys = [], []
    for i, e in enumerate(graph["edges"]):
        p = polys[i]
        if p.size == 0:
            continue
        length = float(e.get("length") or np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        dep = p[:, 0]
        radius = float(np.mean(e.get("radius_profile") or [0.02]))
        curv = float(e.get("curvature_max", 0.0))
        occ = _occlusion_of_points(p[:: max(len(p)//8, 1)], polys, i)
        mid = p[len(p)//2]; dens = 0
        for j, q in enumerate(polys):
            if j != i and q.size and np.any((np.abs(q[:,1]-mid[1])<0.12)&(np.abs(q[:,2]-mid[2])<0.12)):
                dens += 1
        u, v = e["u"], e["v"]
        n_bd = float((u in frontier_ids) + (v in frontier_ids))
        rows.append([length, float(dep.mean()), float(dep.min()), float(dep.max()),
                     radius, curv, occ, float(dens), 0.0, n_bd])
        if u in id_to_idx and v in id_to_idx:
            keys.append(tuple(sorted([id_to_idx[u], id_to_idx[v]])))
        else:
            keys.append(None)
    return (np.array(rows, dtype=np.float32) if rows else np.zeros((0, len(EDGE_FEAT)), np.float32)), keys
