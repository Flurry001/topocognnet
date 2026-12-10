"""Closure of illegal dangling endpoints, a rule step of the Graph Refiner.

A degree-1 end is legal only near the survey border; every interior one is resolved by linking,
deleting or keeping it, all priced in metres and solved jointly as a minimum-cost perfect matching.

  python -m topocognnet.refiner.close_topology --in <graph_dir> --out <out_dir> --dump
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
from pathlib import Path

import networkx as nx
import numpy as np

from .prune_spurs import _arclen, _densify, _merge_deg2, inherit_attrs

SW_ATTR = Path(os.environ.get("SW_ATTR_DIR", "runs/sw/reconstructor/train/attr"))
import os as _os
MAPM = float(_os.environ.get("TCN_MAP_M", 4.0))   # survey side length (m); its border is a legal end

# Action costs, all in metres:
#   end-end link  w_gap*g + w_ang*(a_i+a_j)/2/45 + w_face*face/45 + w_dep*|dz| + w_rad*|dr|
#   T link        w_gap*g + w_ang*a_i/45 + w_dep*|dz| + w_rad*|dr| + t_bias
#   delete edge   del_base + del_len*L + del_conf*conf + del_junc*(junction ends)
#   keep          keep
BORD = 0.12          # an end within this distance of the border is legal (m)
GMAX = 0.60          # link: max gap (m)
AMAX = 60.0          # link: max angle between the outward tangent and the gap (deg)
AMAX_T = 55.0        # same, for T links
FMAX = 80.0          # end-end: max angle between the two facing tangents (deg)
DZMAX = 0.06         # link: max depth difference (m)
RING = 0.80          # no link between nodes closer than this along the graph (avoids small loops)
W_GAP, W_ANG, W_FACE, W_DEP, W_RAD = 1.0, 0.35, 0.25, 3.0, 2.0
T_BIAS = 0.20        # a T link creates a new junction, so it pays a fixed extra cost
LINK_MAX = 0.40      # links costing more than this are never made
W_STUB, STUB_MIN = 0.30, 0.50
#   Short-branch penalty: real branches are not a few cm long, so a link whose joined components
#   total Lc < stub_min costs an extra w_stub * (stub_min - Lc) / stub_min.
KEEP = 0.50
DEL_BASE, DEL_LEN, DEL_CONF, DEL_JUNC = 0.05, 2.00, 0.00, 0.15
#   DEL_CONF is 0: confidence did not separate true from false edges, length did.
NOSUP_CONF = 0.60    # confidence for edges without sliding-window support (new Linker bridges)
TAN_SPAN = 0.15      # arc length used to fit the outward tangent (m)
SNAP = 0.08          # a T link this close to an existing node attaches to that node (m)
ROUNDS = 2


def _deg(edges) -> dict:
    d: dict = {}
    for e in edges:
        d[e["u"]] = d.get(e["u"], 0) + 1
        d[e["v"]] = d.get(e["v"], 0) + 1
    return d


def border_dist(p, mapm: float = MAPM) -> float:
    """Distance from p = (z, y, x) to the horizontal border of [0, mapm]^2 (m)."""
    return float(min(p[1], mapm - p[1], p[2], mapm - p[2]))


def _outdir(pl: np.ndarray, side: int, span: float = TAN_SPAN) -> np.ndarray:
    """Outward unit tangent at one end (side 0 = pl[0], 1 = pl[-1])."""
    P = pl if side == 0 else pl[::-1]
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    k = min(max(int(np.searchsorted(cum, span)), 1), len(P) - 1)
    v = P[0] - P[k]
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        v = P[0] - P[-1]
        n = max(float(np.linalg.norm(v)), 1e-9)
    return v / n


def _ang(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def scan_graph(graph: dict, bord: float = BORD, nosup_conf: float = NOSUP_CONF):
    """-> (edges, PL, deg, ends, conf); ends holds every degree-1 end with an `illegal` flag."""
    edges = [e for e in graph.get("edges", []) if e.get("polyline") and len(e["polyline"]) >= 2]
    PL = [np.asarray(e["polyline"], float) for e in edges]
    deg = _deg(edges)
    conf = []
    for e in edges:
        c = e.get("_conf", e.get("confidence", np.nan))
        conf.append(nosup_conf if (c is None or not np.isfinite(c)) else float(c))
    ends = []
    for k, e in enumerate(edges):
        rp = e.get("radius_profile") or [0.04]
        for side, nid in ((0, e["u"]), (1, e["v"])):
            if deg.get(nid, 0) != 1:
                continue
            p = PL[k][0] if side == 0 else PL[k][-1]
            r = float(rp[0] if side == 0 else rp[-1]) if len(rp) == len(PL[k]) else float(np.mean(rp))
            bd = border_dist(p)
            ends.append(dict(node=nid, edge=k, side=side, p=p, t=_outdir(PL[k], side),
                             L=_arclen(PL[k]), r=r, conf=conf[k], bd=bd, illegal=bd > bord))
    return edges, PL, deg, ends, conf


# -- link candidates ----------------------------------------------------------
def _graph_nx(edges, PL):
    g = nx.Graph()
    for k, e in enumerate(edges):
        w = _arclen(PL[k])
        if g.has_edge(e["u"], e["v"]):
            g[e["u"]][e["v"]]["weight"] = min(g[e["u"]][e["v"]]["weight"], w)
        else:
            g.add_edge(e["u"], e["v"], weight=w)
    return g


def _gdist(gnx, a, b):
    """Shortest-path length between two nodes (m); inf if disconnected."""
    try:
        return float(nx.shortest_path_length(gnx, a, b, weight="weight"))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return float("inf")


def _comp_len(edges, PL, gnx):
    """Node -> component label, and total arc length per component."""
    lab, tot = {}, {}
    for ci, comp in enumerate(nx.connected_components(gnx)):
        for n in comp:
            lab[n] = ci
        tot[ci] = 0.0
    for k, e in enumerate(edges):
        ci = lab.get(e["u"])
        if ci is not None:
            tot[ci] += _arclen(PL[k])
    return lab, tot


def gen_candidates(edges, PL, deg, ends, conf, gnx, *, gmax=GMAX, amax=AMAX, amax_t=AMAX_T,
                   fmax=FMAX, dzmax=DZMAX, ring=RING, w_gap=W_GAP, w_ang=W_ANG, w_face=W_FACE,
                   w_dep=W_DEP, w_rad=W_RAD, t_bias=T_BIAS, snap=SNAP, link_max=LINK_MAX,
                   w_stub=W_STUB, stub_min=STUB_MIN, jfun=None, j_weight=0.0, j_floor=0.3):
    """End-end and T link candidates for each illegal end, sorted by cost.

    Optional jfun(q) in [0, 1] is the junction field; it can only lower a T link's cost (by up to
    j_weight m)."""
    idx = [i for i, en in enumerate(ends) if en["illegal"]]
    dens = [_densify(p, 0.02) for p in PL]
    lab, ctot = _comp_len(edges, PL, gnx)

    def stub(*nids):
        """Short-branch penalty from the total length of the components being joined."""
        if w_stub <= 0 or stub_min <= 0:
            return 0.0
        Lc = sum(ctot.get(c, 0.0) for c in dict.fromkeys(lab.get(n) for n in nids))
        return w_stub * max(0.0, stub_min - Lc) / stub_min

    out = {i: [] for i in idx}
    for i in idx:
        a = ends[i]
        # end-end links
        for j, b in enumerate(ends):
            if j == i or b["edge"] == a["edge"]:
                continue
            v = b["p"] - a["p"]
            g = float(np.linalg.norm(v))
            if g < 1e-6 or g > gmax:
                continue
            u = v / g
            ai, aj = _ang(a["t"], u), _ang(b["t"], -u)
            if ai > amax or aj > amax:
                continue
            face = _ang(a["t"], -b["t"])
            if face > fmax:
                continue
            dz = abs(float(a["p"][0] - b["p"][0]))
            if dz > dzmax:
                continue
            if ring > 0 and _gdist(gnx, a["node"], b["node"]) < ring:
                continue
            c = (w_gap * g + w_ang * (ai + aj) / 2.0 / 45.0 + w_face * face / 45.0
                 + w_dep * dz + w_rad * abs(a["r"] - b["r"]) + stub(a["node"], b["node"]))
            if c > link_max:
                continue
            out[i].append(dict(kind="end", j=j, cost=c, gap=g, ai=ai, aj=aj, face=face, dz=dz))
        # T links into the side of another edge
        for k2 in range(len(edges)):
            if k2 == a["edge"]:
                continue
            D = dens[k2]
            gg = np.linalg.norm(D - a["p"], axis=1)
            m = gg <= gmax
            if not m.any():
                continue
            best = None
            for t in np.flatnonzero(m):
                q = D[t]
                g = float(gg[t])
                if g < 1e-6:
                    continue
                ang = _ang(a["t"], (q - a["p"]) / g)
                if ang > amax_t:
                    continue
                dz = abs(float(a["p"][0] - q[0]))
                if dz > dzmax:
                    continue
                c = (w_gap * g + w_ang * ang / 45.0 + w_dep * dz
                     + w_rad * abs(a["r"] - float(np.mean(edges[k2].get("radius_profile") or [0.04])))
                     + t_bias)
                if best is None or c < best[0]:
                    best = (c, q, g, ang, dz)
            if best is None:
                continue
            c, q, g, ang, dz = best
            c += stub(a["node"])
            jq = 0.0
            if jfun is not None and j_weight > 0:
                jq = float(jfun(q))
                c -= j_weight * max(0.0, jq - j_floor) / max(1e-6, 1.0 - j_floor)
            if c > link_max:
                continue
            eu, ev = edges[k2]["u"], edges[k2]["v"]
            du, dv = float(np.linalg.norm(PL[k2][0] - q)), float(np.linalg.norm(PL[k2][-1] - q))
            snap_node = eu if (du <= dv and du < snap) else (ev if (dv < du and dv < snap) else -1)
            if ring > 0:                     # graph distance to q, approximated via the edge ends
                if min(_gdist(gnx, a["node"], eu) + du, _gdist(gnx, a["node"], ev) + dv) < ring:
                    continue
            out[i].append(dict(kind="T", k2=k2, q=q, snap=snap_node, cost=c, gap=g, ai=ang, dz=dz, j=jq))
        out[i].sort(key=lambda d: d["cost"])
    return out


def del_cost(edges, PL, deg, k, conf, *, del_base=DEL_BASE, del_len=DEL_LEN,
             del_conf=DEL_CONF, del_junc=DEL_JUNC):
    """Cost of deleting edge k: length, confidence, and junctions it would remove."""
    e = edges[k]
    nj = sum(1 for nid in (e["u"], e["v"]) if deg.get(nid, 0) >= 3)
    return del_base + del_len * _arclen(PL[k]) + del_conf * float(conf[k]) + del_junc * nj


# -- joint solve --------------------------------------------------------------
def solve(edges, PL, deg, ends, conf, cands, *, mode="joint", keep=KEEP, dcost=None):
    """One action per illegal end.

    mode: joint (matching), indep (greedy per end), link or del (same matching, restricted actions).
    """
    idx = [i for i, en in enumerate(ends) if en["illegal"]]
    allow_link = mode in ("joint", "indep", "link")
    allow_del = mode in ("joint", "indep", "del")
    ill_of_edge: dict = {}
    for i in idx:
        ill_of_edge.setdefault(ends[i]["edge"], []).append(i)

    def singles(i, pair_del=True):
        """Sorted (cost, action) list for end i alone.

        With pair_del, an edge with two illegal ends is deleted only by the pair action."""
        a = ends[i]
        o = [(keep, dict(op="keep", i=i))]
        if allow_del and (not pair_del or len(ill_of_edge.get(a["edge"], [])) == 1):
            o.append((dcost[a["edge"]], dict(op="del", i=i, k=a["edge"])))
        if allow_link:
            for c in cands[i]:
                if c["kind"] == "T":
                    o.append((c["cost"], dict(op="linkT", i=i, **c)))
                elif not ends[c["j"]]["illegal"]:
                    o.append((c["cost"], dict(op="linkE", i=i, **c)))
        o.sort(key=lambda t: t[0])
        return o

    if mode == "indep":
        used_end, dead = set(), set()
        acts = []
        pool = []
        for i in idx:
            for c in (cands[i] if allow_link else []):
                if c["kind"] == "end":
                    pool.append((c["cost"], i, dict(op="linkE", i=i, **c)))
            for c, a in singles(i, pair_del=False):
                pool.append((c, i, a))
        pool.sort(key=lambda t: t[0])
        done = set()
        for c, i, a in pool:
            if i in done or i in dead:
                continue
            if a["op"] == "linkE":
                j = a["j"]
                if j in used_end or ends[j]["edge"] in dead or (ends[j]["illegal"] and j in done):
                    continue
                used_end.add(j); used_end.add(i)
                if ends[j]["illegal"]:
                    done.add(j)
                    acts.append(dict(a, pair=j))
                else:
                    acts.append(dict(a))
            elif a["op"] == "linkT":
                if a["k2"] in dead or i in used_end:
                    continue
                used_end.add(i)
                acts.append(dict(a))
            elif a["op"] == "del":
                if a["k"] in dead:
                    continue
                dead.add(a["k"]); acts.append(dict(a))
                done.update(ill_of_edge.get(a["k"], []))
            else:
                acts.append(dict(a))
            done.add(i)
        return acts

    # Exact solve with blossom. Each illegal end i has a vertex I_i and a slot D_i, and slots are
    # joined pairwise by zero-cost fillers, so every perfect matching has n edges. I_i-D_i is a
    # single action, I_i-I_j resolves both ends at once (end-end link or deleting a fragment).
    # Weights are OFF - cost, so max weight equals min total cost. Without the D-D fillers,
    # maxcardinality would force every I_i-D_i and pair actions could never be chosen.
    H = nx.Graph()
    best_single = {}
    OFF = 1e4
    for i in idx:
        s = singles(i)
        best_single[i] = s
        H.add_edge(("I", i), ("D", i), weight=OFF - s[0][0], act=("single", i))
    for a_i in range(len(idx)):
        for b_i in range(a_i + 1, len(idx)):
            H.add_edge(("D", idx[a_i]), ("D", idx[b_i]), weight=OFF, act=("filler",))
    if allow_link:
        for i in idx:
            for c in cands[i]:
                if c["kind"] != "end":
                    continue
                j = c["j"]
                if not ends[j]["illegal"] or j <= i:
                    continue
                w = OFF - c["cost"]
                key = (("I", i), ("I", j))
                if not H.has_edge(*key) or H[key[0]][key[1]]["weight"] < w:
                    H.add_edge(*key, weight=w, act=("linkE", i, j, c))
    if allow_del:
        for k, ii in ill_of_edge.items():
            if len(ii) != 2:
                continue
            i, j = ii
            w = OFF - dcost[k]
            key = (("I", i), ("I", j))
            if not H.has_edge(*key) or H[key[0]][key[1]]["weight"] < w:
                H.add_edge(*key, weight=w, act=("del2", i, j, k))
    if not H:
        return []
    M = nx.max_weight_matching(H, maxcardinality=True)
    acts, dead = [], set()
    chosen = []
    for u, v in M:
        a = H[u][v]["act"]
        if a[0] == "filler":
            continue
        chosen.append((H[u][v]["weight"], a))
    chosen.sort(key=lambda t: -t[0])             # cheapest first; later conflicts fall back
    taken = set()                                # ends already linked (each end links once)
    for _, a in chosen:
        if a[0] == "single":
            i = a[1]
            for c, act in best_single[i]:
                # skip actions whose target edge was deleted or whose partner is taken
                if act["op"] == "del" and act["k"] in dead:
                    continue
                if act["op"] == "linkT" and act["k2"] in dead:
                    continue
                if act["op"] == "linkE" and (act["j"] in taken or ends[act["j"]]["edge"] in dead):
                    continue
                if act["op"] == "del":
                    dead.add(act["k"])
                if act["op"] == "linkE":
                    taken.add(act["j"]); taken.add(i)
                acts.append(dict(act))
                break
        elif a[0] == "linkE":
            _, i, j, c = a
            taken.add(i); taken.add(j)
            acts.append(dict(op="linkE", i=i, pair=j, **c))
        elif a[0] == "del2":
            _, i, j, k = a
            dead.add(k)
            acts.append(dict(op="del", i=i, j=j, k=k))
    # drop links that would hang on deleted edges
    keep_acts = []
    for a in acts:
        if a["op"] == "linkT" and a["k2"] in dead:
            keep_acts.append(dict(op="keep", i=a["i"], demoted="linkT-target-deleted")); continue
        if a["op"] in ("linkE", "linkT") and ends[a["i"]]["edge"] in dead:
            continue
        keep_acts.append(a)
    return keep_acts


# -- apply --------------------------------------------------------------------
def apply_actions(graph, edges, PL, ends, acts, hermite_max_face=60.0):
    """Delete, then link; finally merge degree-2 nodes and drop isolated nodes."""
    from .linkd import _slice_profile, _split_polyline, bridge_polyline

    dead = {a["k"] for a in acts if a["op"] == "del"}
    nodes = {n["id"]: dict(n) for n in graph.get("nodes", [])}
    next_nid = (max(nodes) + 1) if nodes else 0
    work = []
    for k, e in enumerate(edges):
        if k in dead:
            continue
        w = copy.deepcopy(e)
        w["polyline"] = [list(map(float, p)) for p in PL[k]]
        work.append(dict(raw=w, pl=PL[k].copy(), orig=k))
    new_edges = []
    for a in acts:
        if a["op"] not in ("linkE", "linkT"):
            continue
        en = ends[a["i"]]
        if en["edge"] in dead:
            continue
        p0 = en["p"]
        r0 = en["r"]
        if a["op"] == "linkE":
            j = a.get("pair", a.get("j"))
            eb = ends[j]
            if eb["edge"] in dead:
                continue
            p1 = eb["p"]
            d = float(np.linalg.norm(p1 - p0))
            if d < 1e-3:
                continue
            pl = (bridge_polyline(p0, p1, en["t"] * d, -eb["t"] * d)
                  if a.get("face", 0.0) <= hermite_max_face else bridge_polyline(p0, p1))
            v_node = eb["node"]
            r = 0.5 * (r0 + eb["r"])
        else:
            q = np.asarray(a["q"], float)
            d = float(np.linalg.norm(q - p0))
            if d < 1e-3:
                continue
            r = 0.5 * (r0 + float(np.mean(edges[a["k2"]].get("radius_profile") or [0.04])))
            if a["snap"] >= 0 and a["snap"] in nodes:
                v_node = a["snap"]
                q = np.asarray(nodes[v_node]["pos"], float)   # end exactly on the existing node
                d = float(np.linalg.norm(q - p0))
                if d < 1e-3:
                    continue
                pl = bridge_polyline(p0, q, en["t"] * d, (q - p0))
            else:
                pl = bridge_polyline(p0, q, en["t"] * d, (q - p0))
                cw = [w for w in work if w["orig"] == a["k2"]]
                if not cw:
                    continue
                w = min(cw, key=lambda w: np.linalg.norm(w["pl"] - q, axis=1).min())
                plw = w["pl"]
                du, dv = float(np.linalg.norm(plw[0] - q)), float(np.linalg.norm(plw[-1] - q))
                if min(du, dv) < 0.01:
                    v_node = w["raw"]["u"] if du <= dv else w["raw"]["v"]
                    q = plw[0] if du <= dv else plw[-1]
                    pl = bridge_polyline(p0, q, en["t"] * d, (q - p0))
                else:
                    pa, pb, ia, ib, ins = _split_polyline(plw, q)
                    if len(pa) < 2 or len(pb) < 2:
                        continue
                    v_node = next_nid; next_nid += 1
                    nodes[v_node] = dict(id=v_node, pos=[float(x) for x in pa[-1]],
                                         node_kind="junction")
                    n_old = len(plw)
                    ra, rb = copy.deepcopy(w["raw"]), copy.deepcopy(w["raw"])
                    ra["polyline"] = [list(map(float, p)) for p in pa]; ra["v"] = v_node
                    rb["polyline"] = [list(map(float, p)) for p in pb]; rb["u"] = v_node
                    for key in ("radius_profile", "depth_profile"):
                        if key in w["raw"]:
                            ra[key] = _slice_profile(w["raw"][key], n_old, ia, ib, ins, True)
                            rb[key] = _slice_profile(w["raw"][key], n_old, ia, ib, ins, False)
                    ra.pop("length", None); rb.pop("length", None)
                    work.remove(w)
                    work.append(dict(raw=ra, pl=pa, orig=w["orig"]))
                    work.append(dict(raw=rb, pl=pb, orig=w["orig"]))
        ne = dict(u=en["node"], v=v_node, polyline=[list(map(float, p)) for p in pl],
                  radius_profile=[float(r)] * len(pl), close_cost=float(a["cost"]),
                  close_op=a["op"])
        new_edges.append(ne)
        a["_polyline"] = ne["polyline"]
        a["_applied"] = True
    out_edges = [w["raw"] for w in work] + new_edges
    for e in out_edges:
        for k in ("_conf", "_plow", "_supf"):
            e.pop(k, None)
    used = set()
    for e in out_edges:
        used.add(e["u"]); used.add(e["v"])
    node_list = [nodes[k] for k in sorted(nodes) if k in used]
    nn, ne_ = _merge_deg2(node_list, out_edges)
    return {"nodes": nn, "edges": ne_}


# -- per-graph entry ----------------------------------------------------------
def close_graph(graph: dict, sw_graph: dict | None = None, *, rounds=ROUNDS, mode="joint",  # noqa: C901
                bord=BORD, keep=KEEP, nosup_conf=NOSUP_CONF, del_base=DEL_BASE, del_len=DEL_LEN,
                del_conf=DEL_CONF, del_junc=DEL_JUNC, **kw):
    g = copy.deepcopy(graph)
    inherit_attrs(g, sw_graph)
    log, keeps_last = [], []
    n_ill0 = None
    for _ in range(max(1, rounds)):
        edges, PL, deg, ends, conf = scan_graph(g, bord, nosup_conf)
        n_ill = sum(1 for e in ends if e["illegal"])
        if n_ill0 is None:
            n_ill0 = n_ill
        if n_ill == 0:
            keeps_last = []
            break
        gnx = _graph_nx(edges, PL)
        cands = gen_candidates(edges, PL, deg, ends, conf, gnx, **kw)
        dcost = [del_cost(edges, PL, deg, k, conf, del_base=del_base, del_len=del_len,
                          del_conf=del_conf, del_junc=del_junc) for k in range(len(edges))]
        acts = solve(edges, PL, deg, ends, conf, cands, mode=mode, keep=keep, dcost=dcost)
        eff = [a for a in acts if a["op"] != "keep"]
        keeps_last = [dict(op="keep", cost=round(float(keep), 4),
                           p=[round(float(x), 4) for x in ends[a["i"]]["p"]],
                           L=round(float(ends[a["i"]]["L"]), 3),
                           conf=round(float(ends[a["i"]]["conf"]), 3))
                      for a in acts if a["op"] == "keep"]
        if not eff:
            break
        g2 = apply_actions(g, edges, PL, ends, acts)
        for a in eff:
            if a["op"] in ("linkE", "linkT") and not a.get("_applied"):
                continue                          # not applied, so not logged
            r = dict(op=a["op"],
                     cost=round(float(dcost[a["k"]] if a["op"] == "del" else a["cost"]), 4),
                     p=[round(float(x), 4) for x in ends[a["i"]]["p"]],
                     L=round(float(ends[a["i"]]["L"]), 3),
                     conf=round(float(ends[a["i"]]["conf"]), 3))
            if a["op"] == "del":
                r["poly"] = [list(map(float, p)) for p in PL[a["k"]]]
            if a["op"] in ("linkE", "linkT"):
                r["gap"] = round(float(a["gap"]), 3); r["ai"] = round(float(a["ai"]), 1)
                r["poly"] = a.get("_polyline")
            log.append(r)
        g = g2
        inherit_attrs(g, sw_graph)
    log += keeps_last
    edges, PL, deg, ends, conf = scan_graph(g, bord, nosup_conf)
    stat = dict(n_illegal_in=n_ill0 or 0,
                n_illegal_out=sum(1 for e in ends if e["illegal"]),
                n_deg1_out=len(ends),
                n_link_end=sum(1 for a in log if a["op"] == "linkE"),
                n_link_t=sum(1 for a in log if a["op"] == "linkT"),
                n_del=sum(1 for a in log if a["op"] == "del"),
                n_keep=sum(1 for a in log if a["op"] == "keep"),
                len_del=float(sum(_arclen(np.asarray(a["poly"], float))
                                  for a in log if a["op"] == "del")),
                actions=log)
    return g, stat


# -- CLI ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sw-dir", type=Path, default=SW_ATTR, help="sliding-window attribute graphs; none disables")
    ap.add_argument("--suffix", default="_swgraph.json")
    ap.add_argument("--sw-suffix", default="_skelgraph.json")
    ap.add_argument("--maps", default="map_env3_0??")
    ap.add_argument("--mode", default="joint", choices=["joint", "indep", "link", "del"])
    ap.add_argument("--bord", type=float, default=BORD)
    ap.add_argument("--keep", type=float, default=KEEP)
    ap.add_argument("--gmax", type=float, default=GMAX)
    ap.add_argument("--amax", type=float, default=AMAX)
    ap.add_argument("--amax-t", type=float, default=AMAX_T)
    ap.add_argument("--fmax", type=float, default=FMAX)
    ap.add_argument("--dzmax", type=float, default=DZMAX)
    ap.add_argument("--ring", type=float, default=RING)
    ap.add_argument("--w-gap", type=float, default=W_GAP)
    ap.add_argument("--w-ang", type=float, default=W_ANG)
    ap.add_argument("--w-face", type=float, default=W_FACE)
    ap.add_argument("--w-dep", type=float, default=W_DEP)
    ap.add_argument("--w-rad", type=float, default=W_RAD)
    ap.add_argument("--t-bias", type=float, default=T_BIAS)
    ap.add_argument("--link-max", type=float, default=LINK_MAX, help="max link cost")
    ap.add_argument("--w-stub", type=float, default=W_STUB, help="short-branch penalty weight (m)")
    ap.add_argument("--stub-min", type=float, default=STUB_MIN, help="short-branch length threshold (m)")
    ap.add_argument("--del-base", type=float, default=DEL_BASE)
    ap.add_argument("--del-len", type=float, default=DEL_LEN)
    ap.add_argument("--del-conf", type=float, default=DEL_CONF)
    ap.add_argument("--del-junc", type=float, default=DEL_JUNC)
    ap.add_argument("--nosup-conf", type=float, default=NOSUP_CONF)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--dump", action="store_true", help="write <map>_close.json with the per-end action log")
    ap.add_argument("--j-dir", type=Path, default=None,
                    help="dir with <map>_topofield_extra.npz (fused junction field J); enables the J reward")
    ap.add_argument("--j-weight", type=float, default=0.0, help="cost discount (m) for a T link at full J response; 0 = off")
    ap.add_argument("--j-floor", type=float, default=0.3, help="no reward below this J response")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    tot = dict(n=0, ill0=0, ill1=0, le=0, lt=0, dl=0, kp=0, ld=0.0)
    for f in sorted(glob.glob(str(a.inp / (a.maps + a.suffix)))):
        m = os.path.basename(f)[: -len(a.suffix)]
        g = json.loads(Path(f).read_text())
        sw = None
        if str(a.sw_dir).lower() != "none":
            p = a.sw_dir / f"{m}{a.sw_suffix}"
            if p.exists():
                sw = json.loads(p.read_text())
        jfun = None
        if a.j_dir is not None and a.j_weight > 0:
            jf = a.j_dir / f"{m}_topofield_extra.npz"
            if jf.exists():
                J = np.load(jf)["J"].astype(np.float32)
                def jfun(q, J=J, rz=2, rxy=4):      # max response within +-1 cm depth, +-2 cm in plane
                    z, y, x = (np.asarray(q, float) / 0.005).astype(int)
                    z0, z1 = max(z - rz, 0), min(z + rz + 1, J.shape[0])
                    y0, y1 = max(y - rxy, 0), min(y + rxy + 1, J.shape[1])
                    x0, x1 = max(x - rxy, 0), min(x + rxy + 1, J.shape[2])
                    return float(J[z0:z1, y0:y1, x0:x1].max()) if (z1 > z0 and y1 > y0 and x1 > x0) else 0.0
            else:
                print(f"[close_topology] {m}: no J field at {jf}, J reward off", flush=True)
        out, st = close_graph(
            g, sw, rounds=a.rounds, mode=a.mode, bord=a.bord, keep=a.keep,
            jfun=jfun, j_weight=a.j_weight, j_floor=a.j_floor,
            nosup_conf=a.nosup_conf, del_base=a.del_base, del_len=a.del_len,
            del_conf=a.del_conf, del_junc=a.del_junc, gmax=a.gmax, amax=a.amax,
            amax_t=a.amax_t, fmax=a.fmax, dzmax=a.dzmax, ring=a.ring, w_gap=a.w_gap,
            w_ang=a.w_ang, w_face=a.w_face, w_dep=a.w_dep, w_rad=a.w_rad, t_bias=a.t_bias,
            link_max=a.link_max, w_stub=a.w_stub, stub_min=a.stub_min)
        (a.out / f"{m}{a.suffix}").write_text(json.dumps(out))
        if a.dump:
            (a.out / f"{m}_close.json").write_text(json.dumps(st))
        tot["n"] += 1; tot["ill0"] += st["n_illegal_in"]; tot["ill1"] += st["n_illegal_out"]
        tot["le"] += st["n_link_end"]; tot["lt"] += st["n_link_t"]
        tot["dl"] += st["n_del"]; tot["kp"] += st["n_keep"]; tot["ld"] += st["len_del"]
        print(f"{m}: illegal {st['n_illegal_in']}->{st['n_illegal_out']} | "
              f"linkE {st['n_link_end']} linkT {st['n_link_t']} del {st['n_del']} "
              f"keep {st['n_keep']} (-{st['len_del']:.2f} m)", flush=True)
    print(f"[close_topology mode={a.mode}] {tot['n']} maps | illegal {tot['ill0']}->{tot['ill1']} | "
          f"linkE {tot['le']} linkT {tot['lt']} del {tot['dl']} ({tot['ld']:.2f} m) keep {tot['kp']}",
          flush=True)


if __name__ == "__main__":
    main()
