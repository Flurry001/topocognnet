"""Radius consensus: make each edge's radius_profile robust, without touching geometry.

Per-vertex samples of the Patch Reconstructor radius field jitter along a pipe, while a true pipe
has one radius. Strategies: edge_median, roll_median, chain, mad_clip, field_consensus, field_win.

  python -m topocognnet.refiner.consensus_radius apply --src <graph_dir> --out <out_dir> --mode edge_median [--maps ...]
  python -m topocognnet.refiner.consensus_radius eval  --src <graph_dir> [--src ...] --gt data/maps [--maps ...]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

STEP = 0.005          # densification step (m), one 5 mm voxel
MATCH_TOL = 0.03      # a dense point within 3 cm of GT is a hit
TRUE_FRAC = 0.9       # edges with at least this hit fraction count as true
R_CLIP = (0.01, 0.08)


# ---------------------------------------------------------------- helpers
def _arc(pl: np.ndarray) -> np.ndarray:
    """Cumulative arc length at each vertex, shape (N,)."""
    pl = np.asarray(pl, float)
    if len(pl) < 2:
        return np.zeros(len(pl))
    d = np.linalg.norm(np.diff(pl, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def _vertex_weights(pl: np.ndarray) -> np.ndarray:
    """Arc-length weight per vertex (sum of the adjacent half segments)."""
    pl = np.asarray(pl, float)
    n = len(pl)
    if n < 2:
        return np.ones(n)
    d = np.linalg.norm(np.diff(pl, axis=0), axis=1)
    w = np.zeros(n)
    w[:-1] += d / 2.0
    w[1:] += d / 2.0
    return np.maximum(w, 1e-9)


def _wmedian(x: np.ndarray, w: np.ndarray) -> float:
    x = np.asarray(x, float); w = np.asarray(w, float)
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float(np.median(x))
    return float(x[np.searchsorted(c, 0.5 * c[-1])])


def _densify(pl, step: float = STEP) -> np.ndarray:
    pl = np.asarray(pl, float)
    if len(pl) < 2:
        return pl.reshape(-1, 3)
    out = []
    for i in range(len(pl) - 1):
        seg = pl[i + 1] - pl[i]
        n = max(int(np.linalg.norm(seg) / step), 1)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(pl[i] + t * seg)
    out.append(pl[-1:])
    return np.concatenate(out)


def _tangent(pl: np.ndarray, at_start: bool, k: int = 3) -> np.ndarray:
    """Unit tangent at an end of the edge, pointing into the edge."""
    pl = np.asarray(pl, float)
    if len(pl) < 2:
        return np.zeros(3)
    if at_start:
        v = pl[min(k, len(pl) - 1)] - pl[0]
    else:
        v = pl[max(-k - 1, -len(pl))] - pl[-1]
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(3)


# ---------------------------------------------------------------- strategies
def edge_median(g: dict, weighted: bool = False, **_) -> dict:
    """(a) One value per edge: the median of its profile."""
    for e in g["edges"]:
        rp = np.asarray(e.get("radius_profile") or [], float)
        if len(rp) == 0:
            continue
        if weighted:
            r = _wmedian(rp, _vertex_weights(e["polyline"])) if len(rp) == len(e["polyline"]) \
                else float(np.median(rp))
        else:
            r = float(np.median(rp))
        e["radius_profile"] = [float(np.clip(r, *R_CLIP))] * len(rp)
    return g


def roll_median(g: dict, win: float = 0.5, **_) -> dict:
    """(b) Rolling median along arc length, centred window of win m."""
    half = float(win) / 2.0
    for e in g["edges"]:
        rp = np.asarray(e.get("radius_profile") or [], float)
        pl = np.asarray(e.get("polyline") or [], float)
        if len(rp) == 0 or len(rp) != len(pl):
            continue
        s = _arc(pl)
        out = np.empty_like(rp)
        for i in range(len(rp)):
            m = np.abs(s - s[i]) <= half
            out[i] = np.median(rp[m])
        e["radius_profile"] = [float(np.clip(v, *R_CLIP)) for v in out]
    return g


def mad_clip(g: dict, nmad: float = 3.0, floor: float = 0.0005, **_) -> dict:
    """(d) Pull points more than nmad*MAD from the edge median back to it (MAD floor in m)."""
    for e in g["edges"]:
        rp = np.asarray(e.get("radius_profile") or [], float)
        if len(rp) < 3:
            continue
        med = float(np.median(rp))
        mad = float(np.median(np.abs(rp - med))) * 1.4826
        thr = max(nmad * mad, nmad * floor)
        out = np.where(np.abs(rp - med) > thr, med, rp)
        e["radius_profile"] = [float(np.clip(v, *R_CLIP)) for v in out]
    return g


def _chains(g: dict, coll_deg: float = 30.0) -> list[list[int]]:
    """Group edges joined at degree-2 nodes and nearly collinear into chains of edge indices."""
    edges = g["edges"]
    inc: dict[int, list[int]] = {}
    for i, e in enumerate(edges):
        inc.setdefault(int(e["u"]), []).append(i)
        inc.setdefault(int(e["v"]), []).append(i)
    cos_thr = -math.cos(math.radians(coll_deg))     # inward tangents at least 180 - coll_deg apart
    parent = list(range(len(edges)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for nid, ids in inc.items():
        if len(ids) != 2:
            continue
        i, j = ids
        if i == j:
            continue
        ti = _tangent(np.asarray(edges[i]["polyline"], float), at_start=(int(edges[i]["u"]) == nid))
        tj = _tangent(np.asarray(edges[j]["polyline"], float), at_start=(int(edges[j]["u"]) == nid))
        if np.linalg.norm(ti) < 1e-9 or np.linalg.norm(tj) < 1e-9:
            continue
        if float(ti @ tj) <= cos_thr:               # nearly opposite inward tangents = collinear
            union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(len(edges)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def chain(g: dict, coll_deg: float = 30.0, **_) -> dict:
    """(c) One arc-length weighted median radius per chain of edges."""
    for grp in _chains(g, coll_deg):
        vals, wts = [], []
        for i in grp:
            e = g["edges"][i]
            rp = np.asarray(e.get("radius_profile") or [], float)
            if len(rp) == 0:
                continue
            pl = np.asarray(e.get("polyline") or [], float)
            w = _vertex_weights(pl) if len(pl) == len(rp) else np.ones(len(rp))
            vals.append(rp); wts.append(w)
        if not vals:
            continue
        r = _wmedian(np.concatenate(vals), np.concatenate(wts))
        r = float(np.clip(r, *R_CLIP))
        for i in grp:
            e = g["edges"][i]
            n = len(e.get("radius_profile") or [])
            if n:
                e["radius_profile"] = [r] * n
    return g


def field_consensus(g: dict, R: np.ndarray | None = None, nb: int = 1, nbz: int = 1,
                    aq: float = 50.0, **_) -> dict:
    """(e) One value per edge from the radius field R, shape (48, >=800, >=800), zyx.

    Each 5 mm point takes the max over +-nb voxels (R peaks on the pipe axis and the skeleton is
    often one voxel off); the edge gets the aq percentile. Without R, falls back to edge_median."""
    if R is None:
        return edge_median(g)
    NZ, NY, NX = R.shape[0] - 1, R.shape[1] - 1, R.shape[2] - 1
    NZ, NY, NX = min(NZ, 47), min(NY, 799), min(NX, 799)
    for e in g["edges"]:
        pl = np.asarray(e.get("polyline") or [], float)
        n = len(e.get("radius_profile") or [])
        if len(pl) < 2 or n == 0:
            continue
        dp = _densify(pl, STEP)
        i = np.floor(dp / 0.005).astype(np.int64)
        z0 = np.clip(i[:, 0], 0, NZ); y0 = np.clip(i[:, 1], 0, NY); x0 = np.clip(i[:, 2], 0, NX)
        acc = None
        for dz in range(-nbz, nbz + 1):
            zz = np.clip(z0 + dz, 0, NZ)
            for dy in range(-nb, nb + 1):
                yy = np.clip(y0 + dy, 0, NY)
                for dx in range(-nb, nb + 1):
                    v = R[zz, yy, np.clip(x0 + dx, 0, NX)]
                    acc = v if acc is None else np.maximum(acc, v)
        acc = acc[acc > 0]
        if len(acc) == 0:
            continue
        r = float(np.clip(np.percentile(acc.astype(np.float32), aq), *R_CLIP))
        e["radius_profile"] = [r] * n
    return g


def field_win(g: dict, R: np.ndarray | None = None, occ: np.ndarray | None = None,
              nb: int = 1, nbz: int = 1, win: float = 1.0, **_) -> dict:
    """(f) Field sampling as in field_consensus, then a per-point weighted median over +-win m.

    Per-point values keep a linked edge that spans two pipes of different radius correct.
    occ is the occupancy field P(pipe) used as weights (equal weights if None)."""
    if R is None:
        return edge_median(g)
    NZ, NY, NX = min(R.shape[0] - 1, 47), min(R.shape[1] - 1, 799), min(R.shape[2] - 1, 799)

    def _wmed(v, w):
        if len(v) == 0:
            return float("nan")
        o = np.argsort(v); v, w = v[o], w[o]; c = np.cumsum(w)
        if c[-1] <= 0:
            return float(np.median(v))
        return float(v[np.searchsorted(c, 0.5 * c[-1])])

    for e in g["edges"]:
        pl = np.asarray(e.get("polyline") or [], float)
        n = len(e.get("radius_profile") or [])
        if len(pl) < 2 or n == 0:
            continue
        dp = _densify(pl, STEP)
        i = np.floor(dp / 0.005).astype(np.int64)
        z0 = np.clip(i[:, 0], 0, NZ); y0 = np.clip(i[:, 1], 0, NY); x0 = np.clip(i[:, 2], 0, NX)
        acc = None
        for dz in range(-nbz, nbz + 1):
            zz = np.clip(z0 + dz, 0, NZ)
            for dy in range(-nb, nb + 1):
                yy = np.clip(y0 + dy, 0, NY)
                for dx in range(-nb, nb + 1):
                    v = R[zz, yy, np.clip(x0 + dx, 0, NX)]
                    acc = v if acc is None else np.maximum(acc, v)
        acc = acc.astype(np.float32)
        w = occ[z0, y0, x0].astype(np.float32) if occ is not None else np.ones(len(acc), np.float32)
        w = np.clip(w, 1e-3, None)
        ok = acc > 0
        if ok.sum() == 0:
            continue
        s_ = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dp, axis=0), axis=1))])
        lo = np.searchsorted(s_, s_ - win); hi = np.searchsorted(s_, s_ + win)
        rr = np.array([_wmed(acc[a:b][ok[a:b]], w[a:b][ok[a:b]]) for a, b in zip(lo, hi)])
        rr = np.clip(np.nan_to_num(rr, nan=float(np.median(acc[ok]))), *R_CLIP)
        # map per-point values back to the polyline vertices by arc length
        sv = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))])
        e["radius_profile"] = [float(x) for x in np.interp(np.linspace(0, s_[-1], n) if n != len(pl)
                                                           else sv, s_, rr)]
    return g


STRATEGIES = {"edge_median": edge_median, "roll_median": roll_median,
              "chain": chain, "mad_clip": mad_clip, "field_consensus": field_consensus,
              "field_win": field_win}


def apply_strategy(g: dict, mode: str, **kw) -> dict:
    g = json.loads(json.dumps(g))          # deep copy; never modify the caller's graph
    if mode == "none":
        return g
    return STRATEGIES[mode](g, **kw)


# ---------------------------------------------------------------- radius evaluation
def _gt_assign(g: dict, gt: dict):
    """Per predicted edge: (hit fraction, radius of the most-hit GT edge, per-vertex GT radius)."""
    from scipy.spatial import cKDTree
    gt_pts, gt_eid, gt_r = [], [], []
    for k, e in enumerate(gt["edges"]):
        pl = np.asarray(e["polyline"], float)
        if len(pl) < 2:
            continue
        dp = _densify(pl)
        gt_pts.append(dp); gt_eid.append(np.full(len(dp), k))
        gt_r.append(float(np.mean(e.get("radius_profile") or [0.0])))
    if not gt_pts:
        return []
    P = np.concatenate(gt_pts); E = np.concatenate(gt_eid); RG = np.asarray(gt_r)
    tree = cKDTree(P)
    out = []
    for e in g["edges"]:
        pl = np.asarray(e.get("polyline") or [], float)
        rp = np.asarray(e.get("radius_profile") or [], float)
        if len(pl) < 2 or len(rp) != len(pl):
            out.append(None); continue
        dp = _densify(pl)
        d, idx = tree.query(dp, k=1)
        hit = d <= MATCH_TOL
        frac = float(hit.mean())
        if hit.sum() == 0:
            out.append((frac, None, None)); continue
        ids, cnt = np.unique(E[idx[hit]], return_counts=True)
        best = int(ids[np.argmax(cnt)])
        # per-vertex GT radius from the GT edge nearest to each vertex
        dv, iv = tree.query(pl, k=1)
        rv = np.where(dv <= MATCH_TOL, RG[E[iv]], np.nan)
        out.append((frac, float(RG[best]), rv))
    return out


def build_assign(graphs: dict, gt_dir: Path, maps: list[str]) -> dict:
    """Precompute GT matches per map; strategies change only radii, so matches are reused."""
    return {M: _gt_assign(graphs[M], json.loads((gt_dir / M / "gt_graph.json").read_text()))
            for M in maps}


def eval_radius(graphs: dict, gt_dir: Path, maps: list[str], tag: str = "",
                assign: dict | None = None) -> dict:
    """Radius error statistics over true edges; graphs is {map: graph dict}."""
    v_err, e_err, e_maxerr, e_r_gt = [], [], [], []
    v_err_pv = []                                   # per vertex, against its own GT edge radius
    n_true = n_all = 0
    for M in maps:
        g = graphs[M]
        A = assign[M] if assign is not None else \
            _gt_assign(g, json.loads((gt_dir / M / "gt_graph.json").read_text()))
        for e, a in zip(g["edges"], A):
            n_all += 1
            if a is None or a[1] is None or a[0] < TRUE_FRAC:
                continue
            n_true += 1
            rp = np.asarray(e["radius_profile"], float)
            rg = a[1]
            err = np.abs(rp - rg)
            v_err.append(err)
            e_err.append(abs(float(np.mean(rp)) - rg))
            e_maxerr.append(float(err.max()))
            e_r_gt.append(rg)
            rv = a[2]
            m = ~np.isnan(rv)
            if m.any():
                v_err_pv.append(np.abs(rp[m] - rv[m]))
    V = np.concatenate(v_err) if v_err else np.zeros(0)
    VP = np.concatenate(v_err_pv) if v_err_pv else np.zeros(0)
    E = np.asarray(e_err); EM = np.asarray(e_maxerr); RG = np.asarray(e_r_gt)
    f = lambda x, q: float(np.percentile(x, q)) if len(x) else float("nan")
    return {"tag": tag, "n_edges_all": n_all, "n_edges_true": n_true,
            "vert_mae_mm": float(V.mean() * 1000) if len(V) else float("nan"),
            "vert_med_mm": f(V, 50) * 1000, "vert_p90_mm": f(V, 90) * 1000,
            "vert_mae_pv_mm": float(VP.mean() * 1000) if len(VP) else float("nan"),
            "edge_mae_mm": float(E.mean() * 1000) if len(E) else float("nan"),
            "edge_med_mm": f(E, 50) * 1000, "edge_p90_mm": f(E, 90) * 1000,
            "edge_maxerr_med_mm": f(EM, 50) * 1000,
            "frac_edge_err_gt5mm": float((E > 0.005).mean()) if len(E) else float("nan"),
            "frac_vert_err_gt5mm": float((V > 0.005).mean()) if len(V) else float("nan"),
            "rel_edge_mae": float((E / np.maximum(RG, 1e-6)).mean()) if len(E) else float("nan")}


# ---------------------------------------------------------------- CLI
def _load(src: Path, M: str) -> dict:
    for pat in (f"{M}_swgraph.json", f"{M}_skelgraph.json", f"{M}.json"):
        p = src / pat
        if p.exists():
            return json.loads(p.read_text())
    raise FileNotFoundError(f"{src}/{M}_*graph.json")


def _name(src: Path, M: str) -> str:
    for pat in (f"{M}_swgraph.json", f"{M}_skelgraph.json", f"{M}.json"):
        if (src / pat).exists():
            return pat
    return f"{M}_swgraph.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode_cmd", choices=["apply", "eval"])
    ap.add_argument("--src", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gt", type=Path, default=Path("data/maps"))
    ap.add_argument("--mode", default="edge_median",
                    choices=["none", "all"] + list(STRATEGIES))
    ap.add_argument("--maps", nargs="*", default=[f"map_env3_{i:03d}" for i in range(40)])
    ap.add_argument("--weighted", action="store_true", help="arc-length weighted median for edge_median")
    ap.add_argument("--win", type=float, default=0.5, help="roll_median window (m)")
    ap.add_argument("--nmad", type=float, default=3.0, help="mad_clip threshold in MADs")
    ap.add_argument("--coll-deg", type=float, default=30.0, help="chain collinearity tolerance (deg)")
    ap.add_argument("--extra-dir", type=Path, default=None,
                    help="dir with <map>_topofield_extra.npz (radius field R) for the field strategies")
    ap.add_argument("--nb", type=int, default=1, help="field neighbourhood radius (voxels, xy)")
    ap.add_argument("--nbz", type=int, default=1, help="field neighbourhood radius (voxels, z)")
    ap.add_argument("--aq", type=float, default=50.0, help="field_consensus percentile along the edge")
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args()
    kw = dict(weighted=a.weighted, win=a.win, nmad=a.nmad, coll_deg=a.coll_deg,
              nb=a.nb, nbz=a.nbz, aq=a.aq)

    _rcache: dict = {}
    _ocache: dict = {}

    def _OCC(M: str):
        """Occupancy field P(pipe), the per-point weights of field_win."""
        f = Path(os.environ.get("SW_OCC_DIR", "runs/sw/reconstructor/train/occ")) / f"{M}_topofield_swocc.npz"
        if not f.exists():
            return None
        if M not in _ocache:
            _ocache.clear()
            _ocache[M] = np.load(f)["occ"].astype(np.float32)
        return _ocache[M]

    def _R(M: str):
        if a.extra_dir is None:
            return None
        if M not in _rcache:
            _rcache.clear()          # keep one map: R is (48, 832, 832) float32, about 133 MB
            _rcache[M] = np.load(a.extra_dir / f"{M}_topofield_extra.npz")["R"].astype(np.float32)
        return _rcache[M]

    if a.mode_cmd == "apply":
        assert a.out is not None, "--out is required"
        a.out.mkdir(parents=True, exist_ok=True)
        for M in a.maps:
            g = apply_strategy(_load(a.src[0], M), a.mode, R=_R(M),
                               occ=(_OCC(M) if a.mode == "field_win" else None), **kw)
            (a.out / _name(a.src[0], M)).write_text(json.dumps(g))
        print(f"[apply] mode={a.mode} maps={len(a.maps)} -> {a.out}", flush=True)
        return

    rows = []
    for src in a.src:
        base = {M: _load(src, M) for M in a.maps}
        asg = build_assign(base, a.gt, a.maps)
        modes = [a.mode] if a.mode != "all" else list(STRATEGIES)
        rows.append(eval_radius(base, a.gt, a.maps, tag=f"{src.name}:none", assign=asg))
        for m in modes:
            if m == "none":
                continue
            gs = {M: apply_strategy(base[M], m, R=_R(M), **kw) for M in a.maps}
            rows.append(eval_radius(gs, a.gt, a.maps, tag=f"{src.name}:{m}", assign=asg))
    for r in rows:
        print(json.dumps(r), flush=True)
    if a.json_out:
        a.json_out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
