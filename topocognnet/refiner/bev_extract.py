"""BEV mask volume -> graph: split into 3D connected components, then thin each one in 2D (cc2d).

Pipes at separated depths fall into different components. Each component is projected to the top view
and skeletonized in 2D (no edge erosion, parallel pipes stay apart); a skeleton pixel takes the
component's mean depth there. Polylines get 3-point smoothing and RDP (8 mm); end spurs under 2 cm are cut.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.ndimage import label
from skimage.morphology import skeletonize

from .bev import NZ, NL, VOXL, ZBIN

_OFFS = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]


def _rdp(P, eps=0.008):
    P = np.asarray(P, float)
    if len(P) < 3:
        return P
    keep = {0, len(P) - 1}
    st = [(0, len(P) - 1)]
    while st:
        i, j = st.pop()
        if j <= i + 1:
            continue
        seg = P[j] - P[i]
        L = np.linalg.norm(seg)
        if L < 1e-9:
            d = np.linalg.norm(P[i + 1:j] - P[i], axis=1)
        else:
            t = np.clip(((P[i + 1:j] - P[i]) @ seg) / (L * L), 0, 1)
            d = np.linalg.norm(P[i + 1:j] - (P[i] + t[:, None] * seg), axis=1)
        k = int(np.argmax(d))
        if d[k] > eps:
            m = i + 1 + k
            keep.add(m)
            st += [(i, m), (m, j)]
    return P[sorted(keep)]


def _graph_2d(sk, zmap, node_offset):
    """2D skeleton (bool) -> (nodes, edges); zmap[y, x] is world z in m."""
    vox = set(map(tuple, np.argwhere(sk)))
    if not vox:
        return [], []
    nbrs = {v: [w for w in ((v[0] + o[0], v[1] + o[1]) for o in _OFFS) if w in vox] for v in vox}
    deg = {v: len(n) for v, n in nbrs.items()}
    node_vox = {v for v, d in deg.items() if d != 2}
    seen = set()
    for v in vox:                                    # pure loops: make any pixel a node
        if v in seen:
            continue
        comp, st = [], [v]
        while st:
            u = st.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.append(u)
            st.extend(w for w in nbrs[u] if w not in seen)
        if not any(u in node_vox for u in comp):
            node_vox.add(comp[0])
    cluster_of, clusters = {}, []
    for v in sorted(node_vox):
        if v in cluster_of:
            continue
        cid = len(clusters)
        mem, st = [], [v]
        while st:
            u = st.pop()
            if u in cluster_of or u not in node_vox:
                continue
            cluster_of[u] = cid
            mem.append(u)
            st.extend(w for w in nbrs[u] if w in node_vox)
        clusters.append(mem)

    def C(v):
        return (float(zmap[v[0], v[1]]), (v[0] + 0.5) * VOXL, (v[1] + 0.5) * VOXL)

    edges, seen_e = [], set()
    for v in cluster_of:
        for w in nbrs[v]:
            if w in cluster_of:
                key = frozenset((v, w))
                if key in seen_e or cluster_of[w] == cluster_of[v]:
                    continue
                seen_e.add(key)
                edges.append({"u": cluster_of[v] + node_offset, "v": cluster_of[w] + node_offset,
                              "polyline": [list(C(v)), list(C(w))]})
            else:
                poly, prev, cur = [v, w], v, w
                while cur not in cluster_of:
                    nxt = [u for u in nbrs[cur] if u != prev]
                    if len(nxt) != 1:
                        break
                    prev, cur = cur, nxt[0]
                    poly.append(cur)
                if cur not in cluster_of:
                    continue
                key = frozenset((poly[1], poly[-2]))
                if key in seen_e:
                    continue
                seen_e.add(key)
                edges.append({"u": cluster_of[v] + node_offset, "v": cluster_of[cur] + node_offset,
                              "polyline": [list(C(q)) for q in poly]})
    nodes = []
    for cid, mem in enumerate(clusters):
        cc = np.mean([C(v) for v in mem], axis=0)
        kind = "junction" if any(deg[v] >= 3 for v in mem) else "endpoint"
        nodes.append(SimpleNamespace(id=cid + node_offset, coord=tuple(float(x) for x in cc), type=kind))
    return nodes, edges


def extract_cc2d(mask24: np.ndarray, min_vox: int = 12):
    """mask24: (NZ, NL, NL) bool in 1 cm depth bins. Returns (nodes, edges) like skeleton_graph."""
    lab, n = label(mask24, structure=np.ones((3, 3, 3), bool))
    nodes_all, edges_all, off = [], [], 0
    zidx = np.arange(NZ, dtype=np.float32)[:, None, None]
    for k in range(1, n + 1):
        comp = lab == k
        if comp.sum() < min_vox:
            continue
        plane = comp.any(0)
        cnt = comp.sum(0).astype(np.float32)
        zmean = (comp * zidx).sum(0) / np.maximum(cnt, 1)          # mean depth bin of the component per pixel
        zmap = (zmean + 0.5) * ZBIN
        sk = skeletonize(plane)
        nd, ed = _graph_2d(sk, zmap, off)
        nodes_all += nd
        edges_all += ed
        off += len(nd)
    # smooth and simplify, then drop short end spurs
    for e in edges_all:
        P = np.asarray(e["polyline"], float)
        if len(P) >= 3:
            Q = P.copy()
            Q[1:-1] = (P[:-2] + P[1:-1] + P[2:]) / 3.0
            P = _rdp(Q)
        e["polyline"] = [list(map(float, q)) for q in P]

    def elen(e):
        P = np.asarray(e["polyline"], float)
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())

    nd_deg = {}
    for e in edges_all:
        nd_deg[e["u"]] = nd_deg.get(e["u"], 0) + 1
        nd_deg[e["v"]] = nd_deg.get(e["v"], 0) + 1
    edges_all = [e for e in edges_all
                 if not (elen(e) < 0.02 and (nd_deg[e["u"]] == 1 or nd_deg[e["v"]] == 1) and e["u"] != e["v"])]
    used = {e["u"] for e in edges_all} | {e["v"] for e in edges_all}
    nodes_all = [nd for nd in nodes_all if nd.id in used]
    return nodes_all, edges_all
