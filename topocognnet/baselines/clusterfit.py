#!/usr/bin/env python3
"""Cluster-and-fit baseline (in the spirit of Jafary, Shojaei and Ehinger, Sensors 2025).

Points sampled along the sliding-window graph are clustered with DBSCAN, each cluster is explained
by straight 3D lines found with RANSAC, and the lines are joined into a graph with one tolerance.
It reads the same input as Graph Refiner and never reads ground truth.

    python -m topocognnet.baselines.clusterfit --sw runs/sw/reconstructor/test/attr --out runs/cfit/medium_t \
        --maps map_env2_300 --eps 0.75 --min-samples 3 --inlier 0.02 --join 0.05 --conf-min 0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

DEFAULT_RADIUS = 0.04       # used only when an edge carries no radius_profile at all
TINY = 1e-9


# 1. points
def resample_graph(d: dict, step: float, conf_min: float):
    """Skeleton graph -> point cloud. Returns (P[n,3], radius[n], conf[n], edge_id[n], info)."""
    pos = {n["id"]: np.asarray(n["pos"], float) for n in d.get("nodes", [])}
    P, R, C, E = [], [], [], []
    n_in = n_used = 0
    for k, e in enumerate(d.get("edges", [])):
        n_in += 1
        if not e.get("exists", True):
            continue
        conf = float(e.get("confidence", 1.0))
        if conf < conf_min:
            continue
        eid = int(e.get("id", k))
        poly = e.get("polyline")
        if not poly or len(poly) < 2:
            u, v = e.get("u"), e.get("v")
            if u in pos and v in pos:
                poly = [pos[u], pos[v]]
            elif poly and len(poly) == 1:
                poly = [poly[0]]
            else:
                continue
        poly = np.asarray(poly, float).reshape(-1, 3)
        rp = np.asarray(e.get("radius_profile") or [], float).ravel()
        if rp.size == 0:
            rp = np.full(len(poly), DEFAULT_RADIUS)
        elif rp.size != len(poly):           # not per-vertex -> use the mean everywhere
            rp = np.full(len(poly), float(np.mean(rp)))
        n_used += 1
        pts, rr = [poly[:1]], [rp[:1]]
        for i in range(len(poly) - 1):
            a, b = poly[i], poly[i + 1]
            L = float(np.linalg.norm(b - a))
            if L <= TINY:                    # coincident vertices: nothing to add
                continue
            n = max(int(np.ceil(L / step)), 1)
            t = np.arange(1, n + 1) / n      # (0, 1]: keeps every vertex and the endpoint
            pts.append(a + t[:, None] * (b - a))
            rr.append(rp[i] + t * (rp[i + 1] - rp[i]))
        pts = np.concatenate(pts)
        rr = np.concatenate(rr)
        P.append(pts); R.append(rr)
        C.append(np.full(len(pts), conf)); E.append(np.full(len(pts), eid, int))
    info = dict(n_input_edges=n_in, n_used_edges=n_used)
    if not P:
        return (np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0, int), info)
    return np.concatenate(P), np.concatenate(R), np.concatenate(C), np.concatenate(E), info


# 3. RANSAC
def _line_dist(Q: np.ndarray, c: np.ndarray, d: np.ndarray):
    """Perpendicular distance of points Q to the line (c, unit d) and their projections."""
    v = Q - c
    proj = v @ d
    perp = v - proj[:, None] * d
    return np.linalg.norm(perp, axis=1), proj


def pca_line(Q: np.ndarray):
    """Total-least-squares line through Q: (centroid, unit direction) or (c, None) if degenerate."""
    c = Q.mean(0)
    X = Q - c
    if len(Q) < 2 or not np.isfinite(X).all():
        return c, None
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    if s[0] < TINY:                          # all points coincide
        return c, None
    d = vt[0]
    return c, d / np.linalg.norm(d)


def _longest_run(t: np.ndarray, max_gap: float) -> np.ndarray:
    """Indices into t of the longest run (by count) of sorted values with consecutive gaps <= max_gap."""
    order = np.argsort(t)
    ts = t[order]
    cuts = np.flatnonzero(np.diff(ts) > max_gap)
    starts = np.concatenate([[0], cuts + 1])
    ends = np.concatenate([cuts + 1, [len(ts)]])
    k = int(np.argmax(ends - starts))
    return order[starts[k]:ends[k]]


def sequential_ransac(P, R, C, E, rng, trials, inlier, min_pts, min_len, one_line,
                      max_gap, top_k=8):
    """Repeatedly extract the straight line with the most inliers from a point set.

    A hypothesis is two random points; its inliers are the points within `inlier` of the
    line. The best hypotheses (by raw inlier count) are refit by PCA and *trimmed* to the
    longest run of inliers with no gap larger than `max_gap` along the line, so a line
    cannot be stitched from leftovers scattered across the cluster. The trimmed run must
    hold at least `min_pts` points and span at least `min_len` metres.
    """
    idx = np.arange(len(P))
    lines = []
    while len(idx) >= max(min_pts, 2):
        Q = P[idx]
        n = len(Q)
        i = rng.integers(0, n, size=trials)
        j = rng.integers(0, n, size=trials)
        D = Q[j] - Q[i]
        L = np.linalg.norm(D, axis=1)
        ok = L > TINY
        if not ok.any():
            break
        D[ok] /= L[ok, None]
        A = Q[i]
        V = Q[None, :, :] - A[:, None, :]                        # (T, n, 3)
        proj = np.einsum("tnk,tk->tn", V, D)
        perp = V - proj[..., None] * D[:, None, :]
        dist = np.linalg.norm(perp, axis=2)                     # (T, n)
        cnt = (dist <= inlier).sum(1)
        cnt[~ok] = 0
        order = np.argsort(-cnt, kind="stable")[:top_k]         # best hypotheses first
        best = None                                             # (count, extent, mask, c, d, tmin, tmax)
        for b in order:
            if cnt[b] < min_pts:
                break
            inl = dist[b] <= inlier
            c, d = pca_line(Q[inl])                             # refit on inliers
            if d is None:
                continue
            dist1, proj1 = _line_dist(Q, c, d)
            inl = dist1 <= inlier                               # recompute inliers once
            if inl.sum() < min_pts:
                continue
            sel = np.flatnonzero(inl)
            run = sel[_longest_run(proj1[sel], max_gap)]        # densest continuous stretch
            if len(run) < min_pts:
                continue
            c, d = pca_line(Q[run])                             # final fit on the kept run
            if d is None:
                continue
            t = (Q[run] - c) @ d
            tmin, tmax = float(t.min()), float(t.max())
            if tmax - tmin < min_len:
                continue
            key = (len(run), tmax - tmin)
            if best is None or key > best[:2]:
                mask = np.zeros(n, bool); mask[run] = True
                best = (len(run), tmax - tmin, mask, c, d, tmin, tmax)
        if best is None:
            break
        _, _, inl, c, d, tmin, tmax = best
        sel = idx[inl]
        lines.append(dict(p0=c + tmin * d, p1=c + tmax * d,
                          r=float(np.median(R[sel])), conf=float(np.mean(C[sel])),
                          n=int(inl.sum()), src=sorted(set(int(x) for x in E[sel]))))
        idx = idx[~inl]
        if one_line:
            break
    return lines


# 4. graph assembly
class _Graph:
    """Fitted segments between union-find nodes.

    Every segment keeps its *fitted* geometry (a, b) fixed; its two ends are attached to
    nodes whose positions may move when nodes are merged or snapped. The exported edge is
    the polyline node(u) -> a -> b -> node(v), so joining never tilts a fitted line: the
    tolerance only buys a short connector at each end (at most `join` long).
    """

    def __init__(self, min_edge: float):
        self.parent: list[int] = []
        self.sum: list[np.ndarray] = []
        self.cnt: list[int] = []
        self.segs: list[dict] = []          # u, v, a, b, r, conf, alive
        self.min_edge = min_edge

    # union-find
    def add_node(self, p) -> int:
        self.parent.append(len(self.parent)); self.sum.append(np.asarray(p, float).copy())
        self.cnt.append(1)
        return len(self.parent) - 1

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> int:
        a, b = self.find(a), self.find(b)
        if a == b:
            return a
        if a > b:
            a, b = b, a                      # keep the smaller id as root (deterministic)
        self.parent[b] = a
        self.sum[a] = self.sum[a] + self.sum[b]
        self.cnt[a] += self.cnt[b]
        return a

    def pos(self, a: int) -> np.ndarray:
        a = self.find(a)
        return self.sum[a] / self.cnt[a]

    def set_pos(self, a: int, p) -> None:
        a = self.find(a)
        self.sum[a] = np.asarray(p, float) * self.cnt[a]

    def add_seg(self, u: int, v: int, a, b, r: float, conf: float):
        self.segs.append(dict(u=u, v=v, a=np.asarray(a, float), b=np.asarray(b, float),
                              r=r, conf=conf, alive=True))

    def cleanup(self) -> None:
        """Re-root ends, drop loops, merge the ends of segments shorter than min_edge, drop duplicates."""
        while True:
            again = False
            seen: dict = {}
            for s in self.segs:
                if not s["alive"]:
                    continue
                s["u"], s["v"] = self.find(s["u"]), self.find(s["v"])
                if s["u"] == s["v"]:
                    s["alive"] = False
                    continue
                if np.linalg.norm(s["b"] - s["a"]) < self.min_edge:
                    self.union(s["u"], s["v"]); s["alive"] = False; again = True
                    break                     # roots changed -> rescan
                key = (min(s["u"], s["v"]), max(s["u"], s["v"]))
                if key in seen:               # duplicate (u,v): keep the more confident one
                    o = seen[key]
                    loser = s if (s["conf"], s["r"]) <= (o["conf"], o["r"]) else o
                    loser["alive"] = False
                    if loser is o:
                        seen[key] = s
                    continue
                seen[key] = s
            if not again:
                return

    def alive(self) -> list[dict]:
        return [s for s in self.segs if s["alive"]]

    def split(self, s: dict, point) -> int:
        """Split alive segment s at `point` (on its fitted line); returns the new node id."""
        f = self.add_node(point)
        s["alive"] = False
        self.add_seg(s["u"], f, s["a"], point, s["r"], s["conf"])
        self.add_seg(f, s["v"], point, s["b"], s["r"], s["conf"])
        return f

    def polyline(self, s: dict) -> list:
        pts = [self.pos(s["u"]), s["a"], s["b"], self.pos(s["v"])]
        out = [pts[0]]
        for q in pts[1:]:
            if np.linalg.norm(q - out[-1]) > TINY:
                out.append(q)
        return [[float(x) for x in q] for q in out]


def _seg_arrays(g: _Graph, segs):
    A = np.stack([s["a"] for s in segs]) if segs else np.zeros((0, 3))
    B = np.stack([s["b"] for s in segs]) if segs else np.zeros((0, 3))
    return A, B


def _merge_pass(g: _Graph, join: float) -> bool:
    """Union every pair of distinct nodes within `join`, except the two ends of one segment
    (a short segment must not collapse onto itself). Returns True only if something merged."""
    segs = g.alive()
    ids = sorted({s["u"] for s in segs} | {s["v"] for s in segs})
    if len(ids) < 2:
        return False
    X = np.stack([g.pos(i) for i in ids])
    pairs = cKDTree(X).query_pairs(join)
    if not pairs:
        return False
    own = {(min(s["u"], s["v"]), max(s["u"], s["v"])) for s in segs}
    changed = False
    for a, b in sorted(pairs):
        ra, rb = g.find(ids[a]), g.find(ids[b])
        if ra == rb or (min(ra, rb), max(ra, rb)) in own:
            continue
        g.union(ra, rb)
        changed = True
    return changed


def _tsnap_pass(g: _Graph, join: float, min_edge: float) -> bool:
    """One T-snap: the (node, foreign segment) pair with the smallest perpendicular distance.
    The segment is split at the foot of the perpendicular and the node is moved onto it."""
    segs = g.alive()
    if len(segs) < 2:
        return False
    ids = sorted({s["u"] for s in segs} | {s["v"] for s in segs})
    X = np.stack([g.pos(i) for i in ids])                        # (N,3)
    A, B = _seg_arrays(g, segs)                                  # (S,3) fitted geometry
    D = B - A
    L = np.linalg.norm(D, axis=1)
    okL = L > TINY
    Dn = np.where(okL[:, None], D / np.maximum(L, TINY)[:, None], 0.0)
    V = X[:, None, :] - A[None, :, :]                            # (N,S,3)
    along = np.einsum("nsk,sk->ns", V, Dn)                       # metres along the segment
    perp = np.linalg.norm(V - along[..., None] * Dn[None], axis=2)
    U = np.array([s["u"] for s in segs]); W = np.array([s["v"] for s in segs])
    nid = np.array(ids)
    incident = (nid[:, None] == U[None, :]) | (nid[:, None] == W[None, :])
    inside = (along > min_edge) & (along < L[None, :] - min_edge) & okL[None, :]
    cand = inside & (perp <= join) & ~incident
    if not cand.any():
        return False
    score = np.where(cand, perp, np.inf)
    n_i, s_i = np.unravel_index(int(np.argmin(score)), score.shape)
    foot = A[s_i] + along[n_i, s_i] * Dn[s_i]
    f = g.split(segs[s_i], foot)
    g.set_pos(ids[n_i], foot)                                    # snap the node onto the line
    g.union(f, ids[n_i])
    return True


def _cross_pass(g: _Graph, join: float, min_edge: float) -> bool:
    """One crossing: closest interior points of two non-adjacent segments within `join` (3D)."""
    segs = g.alive()
    S = len(segs)
    if S < 2:
        return False
    A, B = _seg_arrays(g, segs)
    I, J = np.triu_indices(S, 1)
    P1, Q1, P2, Q2 = A[I], B[I], A[J], B[J]
    d1, d2 = Q1 - P1, Q2 - P2
    r = P1 - P2
    a = (d1 * d1).sum(1); e = (d2 * d2).sum(1)
    b = (d1 * d2).sum(1); c = (d1 * r).sum(1); f = (d2 * r).sum(1)
    denom = a * e - b * b
    nonpar = denom > 1e-6 * np.maximum(a * e, TINY)              # skip (near-)parallel pairs
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(nonpar, (b * f - c * e) / np.where(nonpar, denom, 1.0), np.nan)
        t = np.where(nonpar, (b * s + f) / np.where(e > TINY, e, 1.0), np.nan)
    L1, L2 = np.sqrt(a), np.sqrt(e)
    U = np.array([x["u"] for x in segs]); W = np.array([x["v"] for x in segs])
    adjacent = (U[I] == U[J]) | (U[I] == W[J]) | (W[I] == U[J]) | (W[I] == W[J])
    with np.errstate(invalid="ignore"):
        interior = ((s * L1 > min_edge) & (s * L1 < L1 - min_edge)
                    & (t * L2 > min_edge) & (t * L2 < L2 - min_edge))
    C1 = P1 + s[:, None] * d1; C2 = P2 + t[:, None] * d2
    with np.errstate(invalid="ignore"):
        dist = np.linalg.norm(C1 - C2, axis=1)
        cand = nonpar & interior & ~adjacent & (dist <= join)
    if not cand.any():
        return False
    k = int(np.argmin(np.where(cand, dist, np.inf)))
    fi = g.split(segs[I[k]], C1[k])
    fj = g.split(segs[J[k]], C2[k])
    g.union(fi, fj)
    return True


def assemble_graph(lines, join: float, cross: bool, min_edge: float, max_iter: int = 100000):
    """Fitted straight segments -> connected graph. Nodes carry mean positions; every edge
    keeps its fitted geometry and reaches its nodes through short connectors."""
    g = _Graph(min_edge)
    for ln in lines:
        u = g.add_node(ln["p0"]); v = g.add_node(ln["p1"])
        g.add_seg(u, v, ln["p0"], ln["p1"], ln["r"], ln["conf"])
    g.cleanup()
    it = 0
    while it < max_iter:
        it += 1
        if _merge_pass(g, join):
            g.cleanup(); continue
        if _tsnap_pass(g, join, min_edge):
            g.cleanup(); continue
        if cross and _cross_pass(g, join, min_edge):
            g.cleanup(); continue
        break
    # export
    segs = g.alive()
    roots = sorted({s["u"] for s in segs} | {s["v"] for s in segs})
    remap = {r: k for k, r in enumerate(roots)}
    deg = {k: 0 for k in remap.values()}
    edges = []
    for s in segs:
        u, v = remap[s["u"]], remap[s["v"]]
        deg[u] += 1; deg[v] += 1
        pl = g.polyline(s)
        P = np.asarray(pl, float)
        edges.append(dict(id=len(edges), u=u, v=v, polyline=pl,
                          radius_profile=[float(s["r"])] * len(pl), exists=True,
                          confidence=float(s["conf"]),
                          length=float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())))
    nodes = [dict(id=remap[r], pos=[float(x) for x in g.pos(r)],
                  node_kind=("junction" if deg[remap[r]] >= 3 else "endpoint"),
                  degree=int(deg[remap[r]])) for r in roots]
    return nodes, edges, it


# driver
def process_map(sw: Path, out: Path, name: str, a) -> dict:
    t0 = time.time()
    d = json.loads((sw / f"{name}_skelgraph.json").read_text())
    P, R, C, E, info = resample_graph(d, a.step, a.conf_min)
    rng = np.random.default_rng(a.seed)
    max_gap = a.max_gap if a.max_gap is not None else a.eps
    lines = []
    n_clusters = n_noise = 0
    if len(P) >= 1:
        labels = DBSCAN(eps=a.eps, min_samples=a.min_samples).fit(P).labels_
        n_noise = int((labels == -1).sum())
        for lab in sorted(set(labels.tolist()) - {-1}):
            m = labels == lab
            n_clusters += 1
            if m.sum() < 2:
                continue
            lines += sequential_ransac(P[m], R[m], C[m], E[m], rng, a.trials, a.inlier,
                                       a.min_pts, a.min_len, a.one_line, max_gap)
    nodes, edges, iters = assemble_graph(lines, a.join, not a.no_cross, a.min_edge)
    n_junc = sum(1 for n in nodes if n["degree"] >= 3)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_swgraph.json").write_text(json.dumps(dict(nodes=nodes, edges=edges)))
    params = dict(eps=a.eps, min_samples=a.min_samples, inlier=a.inlier, join=a.join,
                  step=a.step, conf_min=a.conf_min, min_pts=a.min_pts, min_len=a.min_len,
                  trials=a.trials, max_gap=max_gap, one_line=bool(a.one_line), cross=not a.no_cross,
                  min_edge=a.min_edge, seed=a.seed, sw=str(sw))
    counts = dict(points=int(len(P)), noise=n_noise, clusters=n_clusters, lines=len(lines),
                  nodes=len(nodes), edges=len(edges), junctions=n_junc,
                  assembly_iters=iters, **info)
    meta = dict(map=name, params=params, counts=counts,
                lines=[dict(p0=[float(x) for x in ln["p0"]], p1=[float(x) for x in ln["p1"]],
                            r=ln["r"], conf=ln["conf"], n=ln["n"], src=ln["src"]) for ln in lines],
                seconds=round(time.time() - t0, 3))
    (out / f"{name}_cfit_meta.json").write_text(json.dumps(meta))
    print(f"[cfit] {name}: pts={counts['points']} noise={n_noise} clusters={n_clusters} "
          f"lines={len(lines)} nodes={len(nodes)} edges={len(edges)} junctions={n_junc} "
          f"({meta['seconds']:.1f}s)", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--sw", type=Path, required=True, help="dir with <map>_skelgraph.json")
    ap.add_argument("--out", type=Path, required=True, help="output dir (<map>_swgraph.json)")
    ap.add_argument("--maps", nargs="+", required=True)
    ap.add_argument("--eps", type=float, default=0.10, help="DBSCAN eps (m)")
    ap.add_argument("--min-samples", type=int, default=3, help="DBSCAN min_samples")
    ap.add_argument("--inlier", type=float, default=0.04, help="RANSAC inlier distance (m)")
    ap.add_argument("--join", type=float, default=0.10, help="graph assembly tolerance (m)")
    ap.add_argument("--step", type=float, default=0.02, help="polyline resampling step (m)")
    ap.add_argument("--conf-min", type=float, default=0.0, help="drop edges below this confidence")
    ap.add_argument("--min-pts", type=int, default=4, help="min inliers per line")
    ap.add_argument("--min-len", type=float, default=0.10, help="min extent per line (m)")
    ap.add_argument("--trials", type=int, default=300, help="RANSAC 2-point hypotheses per line")
    ap.add_argument("--max-gap", type=float, default=None,
                    help="largest gap between consecutive inliers along a line (m); default = eps")
    ap.add_argument("--one-line", action="store_true", help="single line per cluster (literal variant)")
    ap.add_argument("--no-cross", action="store_true", help="disable the 3D crossing rule")
    ap.add_argument("--min-edge", type=float, default=0.02,
                    help="no edge shorter than this; a split closer than this to a segment end is a merge")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="recompute maps whose output exists")
    a = ap.parse_args()

    done = 0
    for name in a.maps:
        if (a.out / f"{name}_swgraph.json").exists() and not a.force:
            print(f"[cfit] {name}: exists, skip", flush=True)
            continue
        process_map(a.sw, a.out, name, a)
        done += 1
    print(f"[cfit] done {done}/{len(a.maps)} maps -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
