"""Curriculum of clean training graphs for the Graph Refiner, in four levels: one straight pipe,
one shaped pipe, a few pipes and junctions, then complex maps. Each graph is later broken
patch by patch by the Corruption Injector.
"""
from __future__ import annotations

import numpy as np

from topocognnet.procedural.graphschema.schema import CanonicalEdge, CanonicalGraph, CanonicalNode

MAP = 4.0
DEPTH = 0.24
N_POLY = 40


def _volume(map_size=MAP):
    return {"origin": [0.0, 0.0, 0.0], "size": [DEPTH, map_size, map_size],
            "patch_size": [DEPTH, 0.32, 0.32],
            "patch_grid_shape": [1, int(map_size / 0.32) + 1, int(map_size / 0.32) + 1]}


def _one_pipe(rng, shape, map_size=MAP):
    """Return (polyline[N,3] (z,y,x), radius) for one pipe spanning the map."""
    axis = int(rng.integers(2))                    # 0 = along y, 1 = along x
    z0 = float(rng.uniform(0.05, 0.18)); r = float(rng.uniform(0.02, 0.05))
    perp = float(rng.uniform(0.4, map_size - 0.4))
    t = np.linspace(0.0, map_size, N_POLY)
    main = t
    cross = np.full(N_POLY, perp)
    z = np.full(N_POLY, z0)
    if shape == "curved":
        cross = cross + float(rng.uniform(0.25, 0.7)) * np.sin(np.linspace(0, np.pi * rng.uniform(1, 2), N_POLY))
        cross = np.clip(cross, 0.15, map_size - 0.15)
    elif shape == "depth_step":
        z1 = float(np.clip(z0 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.09), 0.04, 0.20))
        ramp = np.clip((t - map_size * 0.45) / (map_size * 0.1), 0, 1)
        z = z0 + (z1 - z0) * ramp
    y, x = (main, cross) if axis == 0 else (cross, main)
    return np.stack([z, y, x], axis=1), r


def _bend_pipe(rng, n_corners, map_size=MAP):
    """One pipe made of straight runs joined at SHARP corners with random turn angles
    (30-90 deg). n_corners=1 -> an L-bend; 2-3 -> a zig-zag. Optional single depth step."""
    margin = 0.35
    z0 = float(rng.uniform(0.05, 0.18)); r = float(rng.uniform(0.02, 0.05))
    corners = None
    for _ in range(80):
        cs = [np.array([rng.uniform(margin, map_size - margin), rng.uniform(margin, map_size - margin)])]
        ang = rng.uniform(0, 2 * np.pi); ok = True
        for c in range(n_corners + 1):
            if c > 0:
                ang += rng.choice([-1, 1]) * rng.uniform(np.deg2rad(30), np.deg2rad(90))
            nxt = cs[-1] + rng.uniform(0.9, 1.9) * np.array([np.cos(ang), np.sin(ang)])
            if not (margin <= nxt[0] <= map_size - margin and margin <= nxt[1] <= map_size - margin):
                ok = False; break
            cs.append(nxt)
        if ok and len(cs) == n_corners + 2:
            corners = np.array(cs); break
    if corners is None:                                # fallback: straight
        return _one_pipe(rng, "straight", map_size)
    pts = [corners[0]]                                 # densify, corners kept exactly (sharp)
    for i in range(len(corners) - 1):
        for a in np.linspace(0, 1, 12)[1:]:
            pts.append(corners[i] + a * (corners[i + 1] - corners[i]))
    yx = np.array(pts)
    z = np.full(len(yx), z0)
    if rng.random() < 0.3:                             # sometimes add a depth step too
        z1 = float(np.clip(z0 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.09), 0.04, 0.20))
        s = np.linspace(0, 1, len(yx)); z = z0 + (z1 - z0) * np.clip((s - 0.4) / 0.15, 0, 1)
    return np.stack([z, yx[:, 0], yx[:, 1]], axis=1), r


def _make_pipe(rng, shape, map_size):
    if shape == "bend":
        return _bend_pipe(rng, 1, map_size)
    if shape == "multi_bend":
        return _bend_pipe(rng, int(rng.integers(2, 4)), map_size)
    return _one_pipe(rng, shape, map_size)


# Level-2 shapes: curves, depth steps and angled bends.
L2_SHAPES = ["curved", "depth_step", "bend", "bend", "multi_bend"]
LX_SHAPES = ["straight", "curved", "depth_step", "bend", "multi_bend"]
MATERIALS = ["STEEL", "PVC", "CONCRETE"]                 # one material per component


def _junction_network(rng, kind, map_size=MAP):
    """A junction (T / Y / X): one JUNCTION node with 3-4 straight arms radiating out. Returns
    (J[y,x], ends[n,2], z0, r) or None if it won't fit."""
    m = 0.5
    z0 = float(rng.uniform(0.05, 0.18)); r = float(rng.uniform(0.02, 0.05))
    for _ in range(60):
        J = np.array([rng.uniform(m + 0.9, map_size - m - 0.9), rng.uniform(m + 0.9, map_size - m - 0.9)])
        b = rng.uniform(0, 2 * np.pi)
        if kind == "Y":
            angs = b + np.array([0, 2 * np.pi / 3, 4 * np.pi / 3]) + rng.uniform(-0.3, 0.3, 3)
        elif kind == "T":
            angs = b + np.array([0.0, np.pi, np.pi / 2 + float(rng.uniform(-0.2, 0.2))])
        else:                                            # X: two crossing lines through J
            a2 = float(rng.uniform(np.pi / 3, 2 * np.pi / 3))
            angs = b + np.array([0.0, np.pi, a2, a2 + np.pi])
        ends, ok = [], True
        for a in angs:
            e = J + float(rng.uniform(0.9, 1.6)) * np.array([np.cos(a), np.sin(a)])
            if not (m <= e[0] <= map_size - m and m <= e[1] <= map_size - m):
                ok = False; break
            ends.append(e)
        if ok:
            return J, np.array(ends), z0, r
    return None


def _arm_poly(J, end, z0, per=12):
    yx = np.array([J + a * (end - J) for a in np.linspace(0, 1, per)])
    return np.stack([np.full(per, z0), yx[:, 0], yx[:, 1]], axis=1)


def _add_component(rng, spec, nid, eid, map_size):
    """Build one component (a single pipe, or a T/Y/X junction network). Returns nodes, edges,
    and updated nid/eid. All edges of the component share one material."""
    nodes, edges = [], []
    mat = str(rng.choice(MATERIALS))
    if spec in ("T", "Y", "X"):
        jn = _junction_network(rng, spec, map_size)
        if jn is None:
            spec = "straight"                            # fallback to a pipe if it won't fit
        else:
            J, ends, z0, r = jn
            jnode = nid
            nodes.append(CanonicalNode(jnode, [z0, float(J[0]), float(J[1])], "JUNCTION"))
            nid += 1
            for e in ends:
                poly = _arm_poly(J, e, z0)
                nodes.append(CanonicalNode(nid, poly[-1].tolist(), "ENDPOINT"))
                edges.append(CanonicalEdge(eid, jnode, nid, polyline=poly.tolist(),
                                           radius_profile=[r] * len(poly), material=mat))
                nid += 1; eid += 1
            return nodes, edges, nid, eid
    poly, r = _make_pipe(rng, spec, map_size)
    nodes += [CanonicalNode(nid, poly[0].tolist(), "ENDPOINT"),
              CanonicalNode(nid + 1, poly[-1].tolist(), "ENDPOINT")]
    edges.append(CanonicalEdge(eid, nid, nid + 1, polyline=poly.tolist(),
                               radius_profile=[r] * len(poly), material=mat))
    return nodes, edges, nid + 2, eid + 1


def make_curriculum(seed: int, level: int, map_size: float = MAP) -> CanonicalGraph:
    """level 1: one straight pipe; 2: one shaped pipe; 3: 2-3 components (pipes AND T/Y/X
    junctions); 4: 4-6 components (complex)."""
    rng = np.random.default_rng(seed)
    if level == 1:
        specs = ["straight"]
    elif level == 2:
        specs = [str(rng.choice(L2_SHAPES))]
    elif level == 3:                                     # pipes + junctions
        pool = LX_SHAPES + ["T", "Y", "X"]
        specs = [str(rng.choice(pool)) for _ in range(int(rng.integers(2, 4)))]
    else:
        pool = LX_SHAPES + ["T", "Y", "X"]
        specs = [str(rng.choice(pool)) for _ in range(int(rng.integers(4, 7)))]

    nodes, edges = [], []
    nid = eid = 0
    for spec in specs:
        cn, ce, nid, eid = _add_component(rng, spec, nid, eid, map_size)
        nodes += cn; edges += ce
    g = CanonicalGraph(f"cur_L{level}_{seed}", nodes, edges, metadata={"volume": _volume(map_size), "level": level})
    g.refresh_geometry()
    return g


if __name__ == "__main__":
    import dataclasses
    from .online_dataset import _scan_order
    from topocognnet.corruption.edge_corruptor import EdgeCorruptor
    from topocognnet.corruption.map_apply import corrupt_map
    corr = EdgeCorruptor("checkpoints/corruption_injector/edge_diffusion.pt", seed=0)
    for level in (1, 2, 3):
        g = make_curriculum(1000 + level, level)
        corr.rng = np.random.default_rng(level)
        noisy, _ = corrupt_map(g, corr)
        print(f"level {level}: clean {len(g.nodes)}n/{len(g.edges)}e -> noisy {len(noisy['nodes'])}n/{len(noisy['edges'])}e")
