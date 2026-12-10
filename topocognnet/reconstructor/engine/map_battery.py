"""Survey-level metrics (Quality, clDice, APLS, junction F1, Dice) of sliding-window fusion results against the
full map GT, in world coordinates. Reads <sw>/<map>_swgraph.json (Patch Reconstructor) and
<sw>/<map>_<name>_swocc.npz (voxel baselines, skeletonized at 0.5). The APLS snap radius is 8 cm.

Environment switches, both off by default:
  TCN_GT_CLIP=intersect  cut GT polylines where they cross the map border instead of clamping their coordinates.
  TCN_APLS_CTRL=<m>      control-point APLS: path pairs also use points every <m> meters along edges, so closed loops are scored.

Usage: python -m topocognnet.reconstructor.engine.map_battery --map map_env2_045 \
          --sw runs/sw/reconstructor/test/attr --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .eval_battery import _nx_graph, _apls_dir, junction_prf, skeleton_graph

VOX = 0.005
import os as _os
MAPM = float(_os.environ.get("TCN_MAP_M", 4.0))   # map side (m); set TCN_MAP_M=2 for 2 m maps
NL = int(MAPM / VOX)                 # 800 (4 m) / 400 (2 m)
NZ = 48


def _polys(edges, nodes):
    pos = {n["id"]: n["pos"] for n in nodes}
    out, radii = [], []
    for e in edges:
        p = e.get("polyline")
        if not p or len(p) < 2:
            u, v = e.get("u"), e.get("v")
            if u in pos and v in pos:
                p = [pos[u], pos[v]]
            else:
                continue
        out.append(np.asarray(p, float))
        rp = e.get("radius_profile") or []
        radii.append(float(np.mean(rp)) if rp else 0.04)
    return out, radii


def _pts(polys, step=0.005):
    o = []
    for p in polys:
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        for i, L in enumerate(seg):
            n = max(int(L / step), 1)
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            o.append(p[i] + t * (p[i + 1] - p[i]))
    if not o:
        return np.zeros((0, 3))
    P = np.concatenate(o)
    m = ((P[:, 1:] >= 0) & (P[:, 1:] <= MAPM)).all(1) & (P[:, 0] >= 0) & (P[:, 0] <= 0.24)
    return P[m]


_BALLS: dict = {}


def _ball(rv: int):
    if rv not in _BALLS:
        r = np.arange(-rv, rv + 1)
        z, y, x = np.meshgrid(r, r, r, indexing="ij")
        _BALLS[rv] = np.argwhere(z * z + y * y + x * x <= rv * rv) - rv
    return _BALLS[rv]


def _stamp_mask(polys, radii) -> np.ndarray:
    """Centerlines and radii to a (48,NL,NL) pipe mask, stamping a ball every 1 cm."""
    M = np.zeros((NZ, NL, NL), bool)
    for p, r in zip(polys, radii):
        rv = max(int(round(r / VOX)), 1)
        ball = _ball(rv)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        pts = []
        for i, L in enumerate(seg):
            n = max(int(L / 0.01), 1)
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            pts.append(p[i] + t * (p[i + 1] - p[i]))
        if not pts:
            continue
        idx = (np.concatenate(pts) / VOX).astype(int)
        for c in idx:
            v = ball + c
            ok = ((v >= 0) & (v < [NZ, NL, NL])).all(1)
            v = v[ok]
            M[v[:, 0], v[:, 1], v[:, 2]] = True
    return M


def ccq_map(pred_polys, gt_polys, tol=0.03):
    P, G = _pts(pred_polys), _pts(gt_polys)
    if len(G) == 0:
        return dict(quality=np.nan, corr=np.nan, comp=np.nan)
    if len(P) == 0:                 # empty prediction: Quality 0, correctness undefined
        return dict(quality=0.0, corr=np.nan, comp=0.0)
    corr = float((cKDTree(G).query(P)[0] <= tol).mean())
    comp = float((cKDTree(P).query(G)[0] <= tol).mean())
    q = corr * len(P) / max(len(P) + (1 - comp) * len(G), 1e-9)
    return dict(quality=q, corr=corr, comp=comp)


def cldice_map(pred_polys, pred_mask, gt_polys, gt_mask):
    P, G = _pts(pred_polys), _pts(gt_polys)
    if len(G) == 0:
        return np.nan
    if len(P) == 0:                 # empty prediction: clDice 0
        return 0.0
    ip = np.clip((P / VOX).astype(int), 0, [NZ - 1, NL - 1, NL - 1])
    ig = np.clip((G / VOX).astype(int), 0, [NZ - 1, NL - 1, NL - 1])
    tp = float(gt_mask[ip[:, 0], ip[:, 1], ip[:, 2]].mean())
    ts = float(pred_mask[ig[:, 0], ig[:, 1], ig[:, 2]].mean())
    return 2 * tp * ts / max(tp + ts, 1e-9)


def dice(a, b):
    return 2 * float((a & b).sum()) / max(float(a.sum() + b.sum()), 1.0)


def _core_gt(gt_nodes, gt_edges, margin=0.0):
    """Clamp GT coordinates into the map frame without changing the topology.

    Most pipes cross the map and end in the halo; clamping moves those ends onto the border
    so they can snap to the predicted border ends."""
    import copy, os
    nodes = copy.deepcopy(gt_nodes)
    edges = copy.deepcopy(gt_edges)
    if os.environ.get("TCN_GT_CLIP", "clamp") == "intersect":
        return _core_gt_intersect(nodes, edges)
    for n in nodes:
        n["pos"] = [n["pos"][0],
                    min(max(n["pos"][1], 0.0), MAPM),
                    min(max(n["pos"][2], 0.0), MAPM)]
    for e in edges:
        pl = e.get("polyline")
        if pl:
            e["polyline"] = [[q[0], min(max(q[1], 0.0), MAPM),
                              min(max(q[2], 0.0), MAPM)] for q in pl]
    return nodes, edges


def _clip_segment(a, b):
    """Liang-Barsky: parameter range [t0, t1] of segment a->b (y, x) inside [0, MAPM]^2, or None."""
    t0, t1 = 0.0, 1.0
    for ax in (0, 1):
        d = b[ax] - a[ax]
        for p, q in ((-d, a[ax] - 0.0), (d, MAPM - a[ax])):
            if abs(p) < 1e-12:
                if q < 0: return None
                continue
            t = q / p
            if p < 0: t0 = max(t0, t)
            else: t1 = min(t1, t)
    return (t0, t1) if t0 <= t1 else None


def _core_gt_intersect(nodes, edges):
    """Cut GT polylines at the map border (TCN_GT_CLIP=intersect).

    Clamping slides the end of a diagonal pipe along the border by up to 24 cm, beyond the APLS
    snap radius; axis-aligned pipes give the same result either way."""
    pos = {n["id"]: n for n in nodes}
    kept = []
    for e in edges:
        pl = e.get("polyline")
        if not pl or len(pl) < 2:
            kept.append(e); continue
        P = [list(map(float, q)) for q in pl]
        pieces, cur = [], []
        for a, b in zip(P[:-1], P[1:]):
            r = _clip_segment(a[1:], b[1:])
            if r is None:
                if cur: pieces.append(cur); cur = []
                continue
            t0, t1 = r
            pa = [a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0, a[2] + (b[2] - a[2]) * t0]
            pb = [a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1, a[2] + (b[2] - a[2]) * t1]
            if not cur or np.linalg.norm(np.asarray(cur[-1]) - np.asarray(pa)) > 1e-9:
                if cur and t0 > 0.0: pieces.append(cur); cur = []
                cur.append(pa)
            cur.append(pb)
            if t1 < 1.0: pieces.append(cur); cur = []
        if cur: pieces.append(cur)
        pieces = [pc for pc in pieces if len(pc) >= 2]
        if not pieces:
            continue                                   # edge lies entirely in the halo
        best = max(pieces, key=lambda pc: np.linalg.norm(np.diff(np.asarray(pc)[:, 1:], axis=0), axis=1).sum())
        e["polyline"] = best
        u, v = e.get("u", e.get("source")), e.get("v", e.get("target"))
        for nid, q in ((u, best[0]), (v, best[-1])):
            n = pos.get(nid)
            if n is not None and not (0.0 <= n["pos"][1] <= MAPM and 0.0 <= n["pos"][2] <= MAPM):
                n["pos"] = [n["pos"][0], q[1], q[2]]
        kept.append(e)
    for n in nodes:                                    # remaining halo nodes fall back to clamping
        n["pos"] = [n["pos"][0], min(max(n["pos"][1], 0.0), MAPM), min(max(n["pos"][2], 0.0), MAPM)]
    return nodes, kept


def _clip_pred(pr_nodes, pr_edges):
    """Clamp the predicted graph into the map frame and drop edges entirely outside it.

    A no-op on 4 m maps; on 2 m maps the fused field extends past the frame."""
    import copy
    pos = lambda n: (n["pos"] if isinstance(n, dict) else tuple(n.coord))
    nodes = [{"id": (n["id"] if isinstance(n, dict) else n.id), "pos": list(pos(n))} for n in pr_nodes]
    def inside(q): return 0.0 <= q[1] <= MAPM and 0.0 <= q[2] <= MAPM
    edges = []
    for e in pr_edges:
        e = copy.deepcopy(e); pl = e.get("polyline") or []
        if pl and not any(inside(q) for q in pl):
            continue
        e["polyline"] = [[q[0], min(max(q[1], 0.0), MAPM), min(max(q[2], 0.0), MAPM)] for q in pl]
        edges.append(e)
    for n in nodes:
        n["pos"] = [n["pos"][0], min(max(n["pos"][1], 0.0), MAPM), min(max(n["pos"][2], 0.0), MAPM)]
    return nodes, edges


# Control-point APLS (TCN_APLS_CTRL=<spacing in m>, off by default). Node-pair APLS only uses endpoints
# and junctions, so a closed loop scores 0 even when predicted perfectly. As in standard APLS (Van Etten 2018),
# both graphs are split into chains of <=2 cm steps; control points are the nodes plus points every `spacing`
# meters of arc length, and they snap to the nearest chain point of the other graph.
def _chain_graph(nodes, edges, step=0.02, spacing=0.5):
    import networkx as nx
    G = nx.Graph()
    pos = {}
    for n in nodes:
        nid = n["id"] if isinstance(n, dict) else n.id
        q = np.asarray(n["pos"] if isinstance(n, dict) else n.coord, float)
        pos[nid] = q
        G.add_node(nid, pos=q)
    ctrl = list(G.nodes)
    k = 0
    for e in edges:
        u, v = e.get("u"), e.get("v")
        pl = e.get("polyline") or []
        P = [np.asarray(q, float) for q in pl] if len(pl) >= 2 else (
            [pos[u], pos[v]] if (u in pos and v in pos) else [])
        if len(P) < 2:
            continue
        if u in pos and v in pos:                      # orient the polyline from u to v
            if (np.linalg.norm(P[0] - pos[v]) + np.linalg.norm(P[-1] - pos[u])
                    < np.linalg.norm(P[0] - pos[u]) + np.linalg.norm(P[-1] - pos[v])):
                P = P[::-1]
        pts, s_at, acc = [P[0]], [0.0], 0.0
        for a, b in zip(P[:-1], P[1:]):
            L = float(np.linalg.norm(b - a))
            if L <= 1e-12:
                continue
            m = max(int(np.ceil(L / step)), 1)
            for j in range(1, m + 1):
                t = j / m
                pts.append(a + t * (b - a)); s_at.append(acc + t * L)
            acc += L
        if acc <= 1e-9:
            continue
        ids = []
        for j, q in enumerate(pts):
            end = u if j == 0 else (v if j == len(pts) - 1 else None)
            if end is not None and end in pos and np.linalg.norm(q - pos[end]) < 1e-6:
                ids.append(end)
            else:
                nid = ("c", k); k += 1
                G.add_node(nid, pos=q); ids.append(nid)
        for end, idx in ((u, 0), (v, -1)):             # bridge polyline ends that miss the node by a few voxels
            if end in pos and ids[idx] != end:
                w = float(np.linalg.norm(pos[end] - pts[idx]))
                if not G.has_edge(end, ids[idx]) or w < G[end][ids[idx]]["weight"]:
                    G.add_edge(end, ids[idx], weight=w)
        for a, b in zip(ids[:-1], ids[1:]):
            w = float(np.linalg.norm(G.nodes[a]["pos"] - G.nodes[b]["pos"]))
            if not G.has_edge(a, b) or w < G[a][b]["weight"]:
                G.add_edge(a, b, weight=w)
        s_at = np.asarray(s_at)
        for j in range(1, int(acc // spacing) + 1):
            s = j * spacing
            if acc - s < 0.5 * spacing:                # too close to the end node
                break
            ctrl.append(ids[int(np.argmin(np.abs(s_at - s)))])
    seen, out = set(), []
    for c in ctrl:
        if c in G and c not in seen:
            seen.add(c); out.append(c)
    return G, out


def _apls_dir_ctrl(ga, ca, gb, snap):
    """Score control-point pairs of graph A against paths in graph B; returns (penalty sum, pair count)."""
    import networkx as nx
    if len(ca) < 2:
        return 0.0, 0
    keys_b = list(gb.nodes)
    tree_b = cKDTree(np.stack([gb.nodes[k]["pos"] for k in keys_b])) if keys_b else None
    snap_map = {}
    for n in ca:
        if tree_b is None:
            snap_map[n] = None; continue
        d, j = tree_b.query(ga.nodes[n]["pos"])
        snap_map[n] = keys_b[j] if d <= snap else None
    la = {a: nx.single_source_dijkstra_path_length(ga, a, weight="weight") for a in ca}
    lb = {}
    tot, cnt = 0.0, 0
    for i, a in enumerate(ca):
        for b in ca[i + 1:]:
            La = la[a].get(b)
            if La is None or La <= 1e-9:
                continue
            cnt += 1
            a2, b2 = snap_map[a], snap_map[b]
            if a2 is None or b2 is None:
                tot += 1.0; continue
            if a2 not in lb:
                lb[a2] = nx.single_source_dijkstra_path_length(gb, a2, weight="weight")
            Lb = lb[a2].get(b2)
            if Lb is None:
                tot += 1.0; continue
            tot += min(1.0, abs(La - Lb) / La)
    return tot, cnt


def apls_map(gt_nodes, gt_edges, pr_nodes, pr_edges, snap=0.08):
    gt_nodes, gt_edges = _core_gt(gt_nodes, gt_edges)
    pr_nodes, pr_edges = _clip_pred(pr_nodes, pr_edges)
    ctrl = _os.environ.get("TCN_APLS_CTRL")
    if ctrl:
        spacing = float(ctrl)
        ga, ca = _chain_graph(gt_nodes, gt_edges, spacing=spacing)
        gb, cb = _chain_graph(pr_nodes, pr_edges, spacing=spacing)
        t1, c1 = _apls_dir_ctrl(ga, ca, gb, snap)
        t2, c2 = _apls_dir_ctrl(gb, cb, ga, snap)
        return 1.0 - (t1 + t2) / (c1 + c2) if (c1 + c2) else np.nan
    ga = _nx_graph(gt_nodes, gt_edges, lambda n: n["pos"])
    gb = _nx_graph(pr_nodes, pr_edges, lambda n: n["pos"])
    t1, c1 = _apls_dir(ga, gb, snap)
    t2, c2 = _apls_dir(gb, ga, snap)
    return 1.0 - (t1 + t2) / max(c1 + c2, 1) if (c1 + c2) else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--map", required=True)
    ap.add_argument("--maps-root", type=Path, default=Path("data/maps"))
    ap.add_argument("--sw", type=Path, default=Path("runs/sw/reconstructor/test/attr"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tol", type=float, default=0.03)
    args = ap.parse_args()

    gt = json.loads((args.maps_root / args.map / "gt_graph.json").read_text())
    gt_polys, gt_radii = _polys(gt["edges"], gt["nodes"])
    gt_mask = _stamp_mask(gt_polys, gt_radii)
    rows = {}

    def add(name, polys, mask, nodes, edges):
        r = ccq_map(polys, gt_polys, args.tol)
        r["cldice"] = cldice_map(polys, mask, gt_polys, gt_mask)
        r["dice"] = dice(mask, gt_mask)
        r["apls"] = apls_map(gt["nodes"], gt["edges"], nodes, edges)
        gn_c, ge_c = _core_gt(gt["nodes"], gt["edges"])
        tp, fp, fn = junction_prf(
            gn_c, ge_c, nodes, edges, args.tol,
            pr_pos=(lambda n: (n["pos"] if isinstance(n, dict)
                               else tuple(n.coord))))
        r["junc"] = [tp, fp, fn]
        rows[name] = r

    sg = args.sw / f"{args.map}_swgraph.json"
    if sg.exists():
        d = json.loads(sg.read_text())
        polys, radii = _polys(d["edges"], d["nodes"])
        add("reconstruction", polys, _stamp_mask(polys, radii), d["nodes"], d["edges"])
    for f in sorted(args.sw.glob(f"{args.map}_*_swocc.npz")):
        name = f.name[len(args.map) + 1:-10]
        occ = np.load(f)["occ"].astype(np.float32)[:, :NL, :NL] > 0.5
        nodes_s, edges_s = skeleton_graph(occ)
        pos_s = {n.id: tuple(n.coord) for n in nodes_s}
        polys = []
        for e in edges_s:
            polys.append(np.asarray(e["polyline"], float))
        add(name, polys, occ, nodes_s, edges_s)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.map}.json").write_text(json.dumps(rows))
    print(f"[map_battery] {args.map}: " + ", ".join(
        f"{k} Q={v['quality']:.3f}" for k, v in rows.items()), flush=True)


if __name__ == "__main__":
    main()
