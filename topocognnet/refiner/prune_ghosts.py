"""Ghost pruning: drop isolated edges that run parallel to a longer pipe close by.

Ghosts are imaging sidelobe or multipath copies of a pipe. They can be long, so a length gate misses
them; the cue is a longer edge running nearly parallel 3 to 20 cm to the side.

  python -m topocognnet.refiner.prune_ghosts --in <graph_dir> --out <out_dir> \
      [--iso dang1] [--lmin 0.2] [--lmax 2.0] [--cmax 0.93] [--rounds 2] [--dump-dropped]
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

from .prune_spurs import (SW_ATTR, _arclen, _densify, _degree, _merge_deg2,
                          inherit_attrs)

# Defaults. Depth offset is not a reliable ghost cue, hence DZ_MODE = "any".
ISO, L_MIN, L_MAX = "dang1", 0.20, 2.0
DLAT_MIN, DLAT_MAX, ANG_MAX, OVL_MIN = 0.03, 0.20, 15.0, 0.60
DZ_MODE, DZ_BAND, DZ_MIN = "any", 0.08, 0.02
C_MAX, MOTHER_RATIO, ROUNDS = 0.93, 1.0, 2

STEP = 0.01          # densification step (m)
TAN_SPAN = 0.06      # tangent half-window (m)


def _tangent(D: np.ndarray, span: float = TAN_SPAN, step: float = STEP) -> np.ndarray:
    """Unit tangent per point, by central difference over +-span m."""
    k = max(int(round(span / step)), 1)
    n = len(D)
    i0 = np.clip(np.arange(n) - k, 0, n - 1)
    i1 = np.clip(np.arange(n) + k, 0, n - 1)
    T = D[i1] - D[i0]
    return T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)


def _components(edges) -> dict:
    """Union-find: {edge index: number of edges in its connected component}."""
    par: dict = {}

    def find(a):
        while par.setdefault(a, a) != a:
            par[a] = par.setdefault(par[a], par[a])
            a = par[a]
        return a

    for e in edges:
        ra, rb = find(e["u"]), find(e["v"])
        if ra != rb:
            par[ra] = rb
    cnt: dict = {}
    for e in edges:
        r = find(e["u"])
        cnt[r] = cnt.get(r, 0) + 1
    return {k: cnt[find(e["u"])] for k, e in enumerate(edges)}


def parallel_score(Dk, Tk, Dj, Tj, dlat_min, dlat_max, ang_max):
    """(overlap fraction, median lateral distance, median dz, median angle) of Dk vs mother Dj.

    Lateral distance is measured in the horizontal plane (dims 1, 2); dim 0 is depth.
    """
    tree = cKDTree(Dj[:, 1:])
    dlat, idx = tree.query(Dk[:, 1:])
    cos = np.abs(np.einsum("ij,ij->i", Tk, Tj[idx]))
    ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))     # folded to [0, 90]
    dz = Dk[:, 0] - Dj[idx, 0]
    m = (dlat >= dlat_min) & (dlat <= dlat_max) & (ang <= ang_max)
    ovl = float(m.mean())
    if not m.any():
        return ovl, np.nan, np.nan, np.nan
    return (ovl, float(np.median(dlat[m])), float(np.median(dz[m])),
            float(np.median(ang[m])))


def ghost_mask(edges, iso=ISO, lmin=L_MIN, lmax=L_MAX,
               dlat_min=DLAT_MIN, dlat_max=DLAT_MAX, ang_max=ANG_MAX,
               ovl_min=OVL_MIN, dz_mode=DZ_MODE, dz_band=DZ_BAND, dz_min=DZ_MIN,
               cmax=C_MAX, mother_ratio=MOTHER_RATIO, nosup="low",
               return_feats=False):
    """Per-edge bool: ghost in this round. Run inherit_attrs on edges first."""
    PL = [np.asarray(e["polyline"], float) for e in edges]
    Ls = [_arclen(p) for p in PL]
    D = [_densify(p, STEP) for p in PL]
    T = [_tangent(d) for d in D]
    deg = _degree(edges)
    ccn = _components(edges)

    out = [False] * len(edges)
    feats = []
    for k, e in enumerate(edges):
        f = dict(L=Ls[k], ovl=0.0, dlat=np.nan, dz=np.nan, ang=np.nan,
                 conf=e.get("_conf", np.nan), mother=-1, why="")
        L = Ls[k]
        if not (lmin <= L <= lmax):
            f["why"] = "len"
            feats.append(f)
            continue
        du, dv = deg.get(e["u"], 0), deg.get(e["v"], 0)
        ndang = int(du == 1) + int(dv == 1)
        if iso == "cc" and ccn[k] != 1:
            f["why"] = "iso"; feats.append(f); continue
        if iso == "dang2" and ndang != 2:
            f["why"] = "iso"; feats.append(f); continue
        if iso == "dang1" and ndang < 1:
            f["why"] = "iso"; feats.append(f); continue
        # confidence gate (cmax >= 1 disables it)
        c = f["conf"]
        if np.isnan(c):
            if nosup == "keep":
                f["why"] = "nosup"; feats.append(f); continue
            c = 0.0
        if cmax < 1.0 and c > cmax:
            f["why"] = "conf"; feats.append(f); continue
        # longer, nearly parallel mother edge
        best = (0.0, np.nan, np.nan, np.nan, -1)
        for j in range(len(edges)):
            if j == k or Ls[j] < mother_ratio * L:
                continue
            ovl, dl, dz, ag = parallel_score(D[k], T[k], D[j], T[j],
                                             dlat_min, dlat_max, ang_max)
            if ovl <= best[0]:
                continue
            if dz_mode == "band" and not (np.isfinite(dz) and abs(dz) <= dz_band):
                continue
            if dz_mode == "deeper" and not (np.isfinite(dz) and dz >= dz_min):
                continue
            best = (ovl, dl, dz, ag, j)
        f.update(ovl=best[0], dlat=best[1], dz=best[2], ang=best[3], mother=best[4])
        if best[0] < ovl_min:
            f["why"] = "par"; feats.append(f); continue
        f["why"] = "DROP"
        out[k] = True
        feats.append(f)
    return (out, feats) if return_feats else out


def prune_graph(graph: dict, sw_graph: dict | None = None, rounds: int = ROUNDS,
                merge: bool = True, **kw) -> tuple[dict, dict]:
    """-> (pruned graph, stats); kw goes to ghost_mask."""
    g = copy.deepcopy(graph)
    edges = [e for e in g.get("edges", [])
             if e.get("polyline") and len(e["polyline"]) >= 2]
    kept_other = [e for e in g.get("edges", []) if e not in edges]
    inherit_attrs({"edges": edges}, sw_graph)
    n0 = len(edges)
    l0 = sum(_arclen(np.asarray(e["polyline"], float)) for e in edges)
    dropped, dfeat = [], []
    for _ in range(max(rounds, 1)):
        m, ft = ghost_mask(edges, return_feats=True, **kw)
        if not any(m):
            break
        dropped += [e for e, f in zip(edges, m) if f]
        dfeat += [x for x, f in zip(ft, m) if f]
        edges = [e for e, f in zip(edges, m) if not f]
        if not edges:
            break
    edges = edges + kept_other
    for e in edges:
        for k in ("_conf", "_plow", "_supf"):
            e.pop(k, None)
    nodes, edges = (_merge_deg2(g["nodes"], edges) if merge else (g["nodes"], edges))
    stat = dict(n_edges_in=n0, len_in=l0, n_dropped=len(dropped),
                len_dropped=sum(_arclen(np.asarray(e["polyline"], float))
                                for e in dropped),
                n_edges_out=len(edges), n_nodes_out=len(nodes),
                dropped=[e["polyline"] for e in dropped],
                dropped_feat=[{k: (None if isinstance(v, float) and not np.isfinite(v)
                                   else v) for k, v in f.items()} for f in dfeat])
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
    ap.add_argument("--iso", choices=["cc", "dang2", "dang1", "none"], default=ISO,
                    help="isolation: cc = alone in its component / dang2 = both ends dangling / "
                         "dang1 = at least one end dangling / none = no requirement")
    ap.add_argument("--lmin", type=float, default=L_MIN, help="min edge length (m)")
    ap.add_argument("--lmax", type=float, default=L_MAX, help="max edge length (m)")
    ap.add_argument("--dlat-min", type=float, default=DLAT_MIN, help="min lateral distance (m)")
    ap.add_argument("--dlat-max", type=float, default=DLAT_MAX, help="max lateral distance (m)")
    ap.add_argument("--ang-max", type=float, default=ANG_MAX, help="max tangent angle (deg)")
    ap.add_argument("--ovl-min", type=float, default=OVL_MIN,
                    help="min fraction of the edge running parallel")
    ap.add_argument("--dz-mode", choices=["any", "band", "deeper"], default=DZ_MODE)
    ap.add_argument("--dz-band", type=float, default=DZ_BAND, help="max |dz| in band mode")
    ap.add_argument("--dz-min", type=float, default=DZ_MIN, help="min dz in deeper mode")
    ap.add_argument("--cmax", type=float, default=C_MAX,
                    help="edges with conf > cmax are kept; >= 1 disables")
    ap.add_argument("--mother-ratio", type=float, default=MOTHER_RATIO,
                    help="min mother edge length = edge length x this")
    ap.add_argument("--nosup", choices=["low", "keep"], default="low")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--dump-dropped", action="store_true",
                    help="also write <map>_dropped.json / <map>_dropfeat.json")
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
            iso=a.iso, lmin=a.lmin, lmax=a.lmax, dlat_min=a.dlat_min,
            dlat_max=a.dlat_max, ang_max=a.ang_max, ovl_min=a.ovl_min,
            dz_mode=a.dz_mode, dz_band=a.dz_band, dz_min=a.dz_min,
            cmax=a.cmax, mother_ratio=a.mother_ratio, nosup=a.nosup)
        (a.out / f"{m}{a.suffix}").write_text(json.dumps(out))
        if a.dump_dropped:
            (a.out / f"{m}_dropped.json").write_text(json.dumps(st["dropped"]))
            (a.out / f"{m}_dropfeat.json").write_text(json.dumps(st["dropped_feat"]))
        tot["n"] += 1; tot["drop"] += st["n_dropped"]
        tot["ld"] += st["len_dropped"]; tot["lin"] += st["len_in"]
        print(f"{m}: -{st['n_dropped']} edges / -{st['len_dropped']:.2f} m "
              f"({st['n_edges_in']}->{st['n_edges_out']} edges, "
              f"{st['n_nodes_out']} nodes)", flush=True)
    print(f"[prune_ghosts] {tot['n']} maps, dropped {tot['drop']} edges / "
          f"{tot['ld']:.2f} m ({100*tot['ld']/max(tot['lin'],1e-9):.2f}% of "
          f"{tot['lin']:.1f} m)", flush=True)


if __name__ == "__main__":
    main()
