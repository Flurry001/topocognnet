"""Global geometry rectification of Graph Refiner graphs: most pipes are straight.

Each ~30 cm patch fragment carries its own small lateral offset, which a local smoother keeps as a
wiggle. Passes (pure geometry): split snakes, straighten, merge collinear edges, drop duplicates.

Usage:  from topocognnet.refiner.rectify import rectify;  graph = rectify(graph)
"""
from __future__ import annotations

import numpy as np


# -- helpers ------------------------------------------------------------------
def _tls_residual(P: np.ndarray):
    """Total-least-squares line through P -> (max perpendicular residual, unit direction)."""
    c = P.mean(0)
    Q = P - c
    _, _, vt = np.linalg.svd(Q, full_matrices=False)
    u = vt[0]
    res = np.linalg.norm(Q - np.outer(Q @ u, u), axis=1)
    return float(res.max()), u


def _elen(pl) -> float:
    pl = np.asarray(pl, float)
    return float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum())


# -- pass 1: per-edge straightening -------------------------------------------
def straighten(graph: dict, tol: float = 0.025) -> dict:
    """Replace every line-explainable edge by its chord; curves (residual > tol) are untouched."""
    out = {"nodes": graph.get("nodes", []), "edges": []}
    for e in graph.get("edges", []):
        pl = np.asarray(e["polyline"], float)
        e2 = dict(e)
        if len(pl) >= 3:
            res, _ = _tls_residual(pl)
            if res < tol:
                rp = e.get("radius_profile") or [0.02]
                e2["polyline"] = [pl[0].tolist(), pl[-1].tolist()]
                e2["radius_profile"] = [float(np.mean(rp))] * 2
        out["edges"].append(e2)
    return out


# -- pass 2: merge collinear chains through degree-2 nodes --------------------
def merge_collinear(graph: dict, ang_deg: float = 12.0, tol: float = 0.025) -> dict:
    """A degree-2 node joining two near-collinear straight edges is a seam vertex -> fuse."""
    nodes = {n["id"]: dict(n) for n in graph.get("nodes", [])}
    edges = [dict(e) for e in graph.get("edges", [])]
    changed = True
    while changed:
        changed = False
        inc: dict = {}
        for k, e in enumerate(edges):
            inc.setdefault(e["u"], []).append(k)
            inc.setdefault(e["v"], []).append(k)
        kind = {n["id"]: str(n.get("node_kind", "")).lower() for n in nodes.values()}
        for nid, ks in inc.items():
            if len(ks) != 2 or ks[0] == ks[1]:
                continue
            if kind.get(nid) == "junction":
                continue
            e1, e2 = edges[ks[0]], edges[ks[1]]
            if e1["u"] == e1["v"] or e2["u"] == e2["v"]:
                continue
            p1 = np.asarray(e1["polyline"], float); p2 = np.asarray(e2["polyline"], float)
            # orient both away from the shared node
            a1 = p1 if e1["u"] == nid else p1[::-1]
            a2 = p2 if e2["u"] == nid else p2[::-1]
            d1 = a1[-1] - a1[0]; d2 = a2[-1] - a2[0]
            n1 = np.linalg.norm(d1); n2 = np.linalg.norm(d2)
            if n1 < 1e-9 or n2 < 1e-9:
                continue
            if float((d1 / n1) @ (d2 / n2)) > -np.cos(np.deg2rad(ang_deg)):
                continue                                     # not collinear (needs ~180 deg)
            joined = np.vstack([a1[::-1], a2[1:]])           # far1 ... node ... far2
            res, _ = _tls_residual(joined)
            if res >= tol:
                continue
            far1 = e1["v"] if e1["u"] == nid else e1["u"]
            far2 = e2["v"] if e2["u"] == nid else e2["u"]
            if far1 == far2:
                continue
            r1 = np.mean(e1.get("radius_profile") or [0.02])
            r2 = np.mean(e2.get("radius_profile") or [0.02])
            w1, w2 = _elen(p1), _elen(p2)
            r = float((r1 * w1 + r2 * w2) / max(w1 + w2, 1e-9))
            merged = dict(e1)
            merged["u"], merged["v"] = far1, far2
            merged["polyline"] = [joined[0].tolist(), joined[-1].tolist()]
            merged["radius_profile"] = [r, r]
            edges = [e for k, e in enumerate(edges) if k not in ks] + [merged]
            nodes.pop(nid, None)
            changed = True
            break                                            # adjacency changed -> rebuild
    return {"nodes": list(nodes.values()), "edges": edges}


# -- pass 3: duplicate co-running edge suppression ----------------------------
def dedup_parallel(graph: dict, dup_lat: float = 0.035, ang_deg: float = 15.0,
                   overlap_frac: float = 0.5) -> dict:
    """Keep the longer of two edges running side by side within `dup_lat` (one pipe seen twice)."""
    edges = [dict(e) for e in graph.get("edges", [])]
    info = []
    for e in edges:
        pl = np.asarray(e["polyline"], float)
        d = pl[-1] - pl[0]; L = np.linalg.norm(d)
        u = d / L if L > 1e-9 else np.array([0.0, 1.0, 0.0])
        info.append((u, pl.mean(0), pl, _elen(pl)))
    drop = set()
    order = sorted(range(len(edges)), key=lambda k: -info[k][3])   # long edges win
    for oi, i in enumerate(order):
        if i in drop:
            continue
        ui, mi, pi, Li = info[i]
        for j in order[oi + 1:]:
            if j in drop:
                continue
            uj, mj, pj, Lj = info[j]
            if abs(float(ui @ uj)) < np.cos(np.deg2rad(ang_deg)):
                continue
            dm = mj - mi
            lat = float(np.linalg.norm(dm - (dm @ ui) * ui))
            if lat > dup_lat:
                continue
            si = pi @ ui; sj = pj @ ui
            ov = min(si.max(), sj.max()) - max(si.min(), sj.min())
            if ov > overlap_frac * min(Li, Lj):
                drop.add(j)
    if not drop:
        return graph
    kept = [e for k, e in enumerate(edges) if k not in drop]
    deg: dict = {}
    for e in kept:
        deg[e["u"]] = deg.get(e["u"], 0) + 1
        deg[e["v"]] = deg.get(e["v"], 0) + 1
    # node_kind is kept: dropping a duplicate arm does not undo a junction.
    nodes = [n for n in graph.get("nodes", []) if deg.get(n["id"], 0) > 0]
    return {"nodes": nodes, "edges": kept}


def split_lateral(graph: dict, res_thr: float = 0.04, min_len: float = 0.4) -> dict:
    """Split snake edges that drift from one parallel pipe to its neighbour into straight runs.

    Their line-fit residual is about half the pipe spacing, well above same-line jitter (< 2.5 cm)."""
    out_edges = []
    nodes = list(graph.get("nodes", []))
    nid = max((int(n["id"]) if str(n["id"]).isdigit() else 0 for n in nodes), default=-1) + 1
    work = list(graph.get("edges", []))
    while work:
        e = work.pop()
        pl = np.asarray(e["polyline"], float)
        if len(pl) < 8 or _elen(pl) < min_len:
            out_edges.append(e); continue
        res, _ = _tls_residual(pl)
        if res < res_thr:
            out_edges.append(e); continue
        # best 2-piece split (recursive: an S-snake needs 3+ pieces, halves go back on the stack)
        best = (res, -1)
        for k in range(4, len(pl) - 4):
            m = max(_tls_residual(pl[:k + 1])[0], _tls_residual(pl[k:])[0])
            if m < best[0]:
                best = (m, k)
        if best[1] < 0 or best[0] > 0.85 * res:
            out_edges.append(e); continue                     # splitting doesn't help -> keep
        k = best[1]
        r = float(np.mean(e.get("radius_profile") or [0.02]))
        cut = pl[k]
        for j, half in enumerate([pl[:k + 1], pl[k:]]):
            e2 = dict(e)
            e2["id"] = f"{e.get('id', 0)}_s{j}{nid}"
            e2["polyline"] = [p.tolist() for p in half]
            e2["radius_profile"] = [r] * len(half)
            if j == 0:
                e2["v"] = nid                                 # cut end -> fresh endpoint node
            else:
                e2["u"] = nid
            work.append(e2)
        nodes.append({"id": nid, "pos": [float(x) for x in cut], "node_kind": "endpoint"})
        nid += 1
    return {"nodes": nodes, "edges": out_edges}


def rectify(graph: dict, tol: float = 0.025, dup_lat: float = 0.035) -> dict:
    """split-snakes -> straighten -> collinear-merge -> dedup. Pure geometry, no learning."""
    g = split_lateral(graph)
    g = straighten(g, tol=tol)
    g = merge_collinear(g, tol=tol)
    g = dedup_parallel(g, dup_lat=dup_lat)
    return g
