"""Spur pruning: drop short, dangling, low-confidence edges from a predicted graph.

Uses only inference-time signals (length, dangling ends, confidence inherited from the sliding-window
graph), repeats for several rounds, then merges degree-2 nodes and drops isolated nodes.

  python -m topocognnet.refiner.prune_spurs --in <graph_dir> --out <out_dir> \
      [--lmax 0.5] [--cmin 0.92] ...
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SW_ATTR = Path(os.environ.get("SW_ATTR_DIR", "runs/sw/reconstructor/train/attr"))

# Defaults: max length (m), min confidence, min dangling ends, rounds.
L_MAX, C_MIN, MIN_DANG, ROUNDS = 0.5, 0.95, 0, 3


def _densify(p: np.ndarray, step: float = 0.01) -> np.ndarray:
    out = []
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    for i, L in enumerate(seg):
        n = max(int(L / step), 1)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(p[i] + t * (p[i + 1] - p[i]))
    out.append(p[-1:])
    return np.concatenate(out)


def _arclen(p: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def _out_dir(pl: np.ndarray, end: int, span: float = 0.08) -> np.ndarray:
    """Unit direction from one end into the edge, over span m (end 0 = start, 1 = end)."""
    p = pl if end == 0 else pl[::-1]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    k = min(max(int(np.searchsorted(s, span)), 1), len(p) - 1)
    d = p[k] - p[0]
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-9 else np.zeros(3)


def inherit_attrs(graph: dict, sw_graph: dict | None, radius: float = 0.06) -> None:
    """Set `_conf` / `_plow` / `_supf` on each edge in place.

    Edges without their own confidence take the median attribute of the nearest sliding-window
    centerline points within `radius` (sampled every 1 cm). Edges with no support at all, such as
    new Linker bridges, get `_supf` = 0 and `_conf` = nan."""
    if sw_graph is not None:
        P, C, L = [], [], []
        for e in sw_graph.get("edges", []):
            pl = e.get("polyline")
            if not pl or len(pl) < 2:
                continue
            d = _densify(np.asarray(pl, float))
            P.append(d)
            C.append(np.full(len(d), float(e.get("confidence", 1.0))))
            L.append(np.full(len(d), float(e.get("p_low", 1.0))))
        tree = cKDTree(np.concatenate(P)) if P else None
        C = np.concatenate(C) if C else None
        L = np.concatenate(L) if L else None
    else:
        tree = None

    for e in graph.get("edges", []):
        pl = e.get("polyline")
        if not pl or len(pl) < 2:
            e["_conf"], e["_plow"], e["_supf"] = np.nan, np.nan, 0.0
            continue
        if "confidence" in e:
            e["_conf"] = float(e["confidence"])
            e["_plow"] = float(e.get("p_low", e["confidence"]))
            e["_supf"] = 1.0
            continue
        if tree is None:
            e["_conf"], e["_plow"], e["_supf"] = np.nan, np.nan, 0.0
            continue
        D = _densify(np.asarray(pl, float))
        d, i = tree.query(D)
        ok = d <= radius
        e["_supf"] = float(ok.mean())
        e["_conf"] = float(np.median(C[i][ok])) if ok.any() else np.nan
        e["_plow"] = float(np.median(L[i][ok])) if ok.any() else np.nan


def _degree(edges) -> dict:
    deg: dict = {}
    for e in edges:
        deg[e["u"]] = deg.get(e["u"], 0) + 1
        deg[e["v"]] = deg.get(e["v"], 0) + 1
    return deg


def spur_mask(edges, lmax=L_MAX, cmin=C_MIN, plmin=0.0, min_dang=MIN_DANG,
              cont_max=180.0, par_min=0.0, par_r=0.12, nosup="low"):
    """Per-edge bool: drop in this round. Run inherit_attrs on edges first."""
    PL = [np.asarray(e["polyline"], float) for e in edges]
    Ls = [_arclen(p) for p in PL]
    deg = _degree(edges)
    inc: dict = {}
    for k, e in enumerate(edges):
        inc.setdefault(e["u"], []).append((k, 0))
        inc.setdefault(e["v"], []).append((k, 1))
    need_par = par_min > 0.0
    trees = [cKDTree(_densify(p, 0.02)) for p in PL] if need_par else None

    out = [False] * len(edges)
    for k, e in enumerate(edges):
        L = Ls[k]
        if L >= lmax:
            continue
        du, dv = deg.get(e["u"], 0), deg.get(e["v"], 0)
        ndang = int(du == 1) + int(dv == 1)
        if ndang < min_dang:
            continue
        # confidence gate
        c, pv = e.get("_conf", np.nan), e.get("_plow", np.nan)
        if np.isnan(c):
            if nosup == "keep":            # keep edges without sliding-window support
                continue
            c = pv = 0.0                   # nosup == "low": lowest confidence
        if cmin > 0.0 and c >= cmin:
            continue
        if plmin > 0.0 and pv >= plmin:
            continue
        # branch-angle gate: a straight continuation (large angle) is kept as a real pipe
        if cont_max < 180.0:
            cont = -1.0
            for nid, endi in ((e["u"], 0), (e["v"], 1)):
                if deg.get(nid, 0) < 2:
                    continue
                d0 = _out_dir(PL[k], endi)
                for (k2, e2i) in inc.get(nid, []):
                    if k2 == k:
                        continue
                    d1 = _out_dir(PL[k2], e2i)
                    a = float(np.degrees(np.arccos(np.clip(float(d0 @ d1), -1, 1))))
                    cont = max(cont, a)
            if cont >= cont_max:
                continue
        # duplicate-trace gate: overlap with a longer edge
        if need_par:
            D = _densify(PL[k])
            par = 0.0
            for k2 in range(len(edges)):
                if k2 == k or Ls[k2] <= L:
                    continue
                par = max(par, float((trees[k2].query(D)[0] <= par_r).mean()))
            if par < par_min:
                continue
        out[k] = True
    return out


def _merge_deg2(nodes, edges):
    """Merge degree-2 nodes and drop isolated ones; returns renumbered (nodes, edges)."""
    edges = [copy.deepcopy(e) for e in edges]
    pos = {n["id"]: np.asarray(n["pos"], float) for n in nodes}
    changed = True
    while changed:
        changed = False
        deg = _degree(edges)
        inc: dict = {}
        for k, e in enumerate(edges):
            inc.setdefault(e["u"], []).append(k)
            inc.setdefault(e["v"], []).append(k)
        for nid, ks in inc.items():
            if deg.get(nid, 0) != 2 or len(ks) != 2:
                continue
            k1, k2 = ks
            e1, e2 = edges[k1], edges[k2]
            o1 = e1["v"] if e1["u"] == nid else e1["u"]
            o2 = e2["v"] if e2["u"] == nid else e2["u"]
            if o1 == o2 or e1 is None or e2 is None:
                continue                     # merging a 2-cycle would make a self-loop
            p1 = np.asarray(e1["polyline"], float)
            p2 = np.asarray(e2["polyline"], float)
            r1 = list(e1.get("radius_profile") or [])
            r2 = list(e2.get("radius_profile") or [])
            # orient p1 to end at nid and p2 to start at nid
            if e1["u"] == nid:
                p1 = p1[::-1]; r1 = r1[::-1]
            if e2["v"] == nid:
                p2 = p2[::-1]; r2 = r2[::-1]
            keep = e1 if _arclen(p1) >= _arclen(p2) else e2
            new = copy.deepcopy(keep)
            new["u"], new["v"] = o1, o2
            new["polyline"] = np.concatenate([p1, p2[1:]]).tolist()
            if r1 and r2 and len(r1) == len(p1) and len(r2) == len(p2):
                new["radius_profile"] = r1 + r2[1:]
            elif r1 or r2:
                new["radius_profile"] = [float(np.mean((r1 or []) + (r2 or [])))] * \
                                        (len(p1) + len(p2) - 1)
            new.pop("length", None)
            edges = [e for j, e in enumerate(edges) if j not in (k1, k2)] + [new]
            changed = True
            break
    # rebuild the node table
    used = set()
    for e in edges:
        used.add(e["u"]); used.add(e["v"])
    deg = _degree(edges)
    remap, out_nodes = {}, []
    for n in nodes:
        if n["id"] not in used:
            continue
        remap[n["id"]] = len(out_nodes)
        m = copy.deepcopy(n)
        m["id"] = remap[n["id"]]
        m["node_kind"] = "junction" if deg.get(n["id"], 0) >= 3 else "endpoint"
        out_nodes.append(m)
    out_edges = []
    for i, e in enumerate(edges):
        if e["u"] not in remap or e["v"] not in remap:
            continue
        m = copy.deepcopy(e)
        m["id"] = len(out_edges)
        m["u"], m["v"] = remap[e["u"]], remap[e["v"]]
        out_edges.append(m)
    return out_nodes, out_edges


def prune_graph(graph: dict, sw_graph: dict | None = None, rounds: int = ROUNDS,
                merge: bool = True, **kw) -> tuple[dict, dict]:
    """-> (pruned graph, stats); kw goes to spur_mask."""
    g = copy.deepcopy(graph)
    edges = [e for e in g.get("edges", []) if e.get("polyline") and len(e["polyline"]) >= 2]
    kept_other = [e for e in g.get("edges", []) if e not in edges]
    inherit_attrs({"edges": edges}, sw_graph)
    n0, l0 = len(edges), sum(_arclen(np.asarray(e["polyline"], float)) for e in edges)
    dropped = []
    for _ in range(max(rounds, 1)):
        m = spur_mask(edges, **kw)
        if not any(m):
            break
        dropped += [e for e, f in zip(edges, m) if f]
        edges = [e for e, f in zip(edges, m) if not f]
        if not edges:
            break
    edges = edges + kept_other
    for e in edges:
        for k in ("_conf", "_plow", "_supf"):
            e.pop(k, None)
    nodes, edges = (_merge_deg2(g["nodes"], edges) if merge
                    else (g["nodes"], edges))
    stat = dict(n_edges_in=n0, len_in=l0, n_dropped=len(dropped),
                len_dropped=sum(_arclen(np.asarray(e["polyline"], float))
                                for e in dropped),
                n_edges_out=len(edges), n_nodes_out=len(nodes),
                dropped=[e["polyline"] for e in dropped])
    return {"nodes": nodes, "edges": edges}, stat


# -- CLI ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sw-dir", type=Path, default=SW_ATTR,
                    help="sliding-window attribute graphs (confidence, p_low); none disables")
    ap.add_argument("--suffix", default="_swgraph.json")
    ap.add_argument("--sw-suffix", default="_skelgraph.json")
    ap.add_argument("--maps", default="map_env3_0??")
    ap.add_argument("--lmax", type=float, default=L_MAX, help="max edge length L_max (m)")
    ap.add_argument("--cmin", type=float, default=C_MIN,
                    help="min confidence c_min: edges with conf >= c_min are kept; 0 disables")
    ap.add_argument("--plmin", type=float, default=0.0, help="p_low gate; 0 = off")
    ap.add_argument("--min-dang", type=int, default=MIN_DANG,
                    help="min degree-1 ends (1 = dangling branch, 2 = free fragments only, 0 = any)")
    ap.add_argument("--cont-max", type=float, default=180.0,
                    help="branch-angle gate (deg): keep if the angle to a neighbour edge >= this; 180 = off")
    ap.add_argument("--par-min", type=float, default=0.0,
                    help="duplicate-trace gate: keep if overlap with a longer edge < this; 0 = off")
    ap.add_argument("--par-r", type=float, default=0.12)
    ap.add_argument("--nosup", choices=["low", "keep"], default="low",
                    help="edges without sliding-window support (Linker bridges): low confidence or always keep")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--no-merge", action="store_true", help="do not merge degree-2 nodes")
    ap.add_argument("--dump-dropped", action="store_true",
                    help="also write <map>_dropped.json with the dropped polylines")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    tot = dict(n=0, drop=0, ld=0.0, lin=0.0)
    for f in sorted(glob.glob(str(a.inp / (a.maps + a.suffix)))):
        m = os.path.basename(f)[: -len(a.suffix)]
        g = json.loads(Path(f).read_text())
        sw = None
        if str(a.sw_dir).lower() != "none":
            p = a.sw_dir / f"{m}{a.sw_suffix}"
            if p.exists():
                sw = json.loads(p.read_text())
        out, st = prune_graph(
            g, sw, rounds=a.rounds, merge=not a.no_merge,
            lmax=a.lmax, cmin=a.cmin, plmin=a.plmin, min_dang=a.min_dang,
            cont_max=a.cont_max, par_min=a.par_min, par_r=a.par_r, nosup=a.nosup)
        (a.out / f"{m}{a.suffix}").write_text(json.dumps(out))
        if a.dump_dropped:
            (a.out / f"{m}_dropped.json").write_text(json.dumps(st["dropped"]))
        tot["n"] += 1; tot["drop"] += st["n_dropped"]
        tot["ld"] += st["len_dropped"]; tot["lin"] += st["len_in"]
        print(f"{m}: -{st['n_dropped']} edges / -{st['len_dropped']:.2f} m "
              f"({st['n_edges_in']}->{st['n_edges_out']} edges, "
              f"{st['n_nodes_out']} nodes)", flush=True)
    print(f"[prune_spurs] {tot['n']} maps, dropped {tot['drop']} edges / "
          f"{tot['ld']:.2f} m ({100*tot['ld']/max(tot['lin'],1e-9):.2f}% of "
          f"{tot['lin']:.1f} m)", flush=True)


if __name__ == "__main__":
    main()
