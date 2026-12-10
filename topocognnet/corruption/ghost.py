"""Ghost-echo injection for the Corruption Injector.

Learned imaging hallucinates deeper, laterally offset, thinner, fragmented copies of strong pipes.
add_ghost_echoes samples them from a calibrated library (ghost_calibrate.py); add_ghost_bundles is
the parametric fallback. Injected edges carry ghost=True and are always labelled false.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def _densify(pl: np.ndarray, step: float = 0.02) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pl, axis=0), axis=1)
    out = [pl[0]]
    for i, L in enumerate(seg):
        n = max(1, int(L / step))
        for k in range(1, n + 1):
            out.append(pl[i] + (k / n) * (pl[i + 1] - pl[i]))
    return np.asarray(out)


def _straight_hosts(gt_polys, min_len=0.7, tol=0.02):
    """Clean polylines a ghost can shadow: long and straight (strong coherent reflector)."""
    hosts = []
    for pl in gt_polys:
        pl = np.asarray(pl, float)
        if len(pl) < 2:
            continue
        chord = float(np.linalg.norm(pl[-1] - pl[0]))
        if chord < min_len:
            continue
        c = pl.mean(0)
        _, _, vt = np.linalg.svd(pl - c, full_matrices=False)
        res = np.linalg.norm((pl - c) - np.outer((pl - c) @ vt[0], vt[0]), axis=1)
        if float(res.max()) < tol:
            hosts.append(pl)
    return hosts


def add_ghost_bundles(nodes: list, edges: list, gt_polys, rng, *, severity: float = 1.0,
                      p_bundle: float = 0.35, max_bundles: int = 2, min_clear: float = 0.10,
                      bundle_lib=None, zmax: float = 0.24, conf_lib=None, depth_weight=None):
    """Parametric ghost bundles beside long straight pipes (fallback without a ghost library).

    conf_lib draws confidence/p_low from observed false-edge buckets; depth_weight (4,) only tilts
    the host choice by depth, the total rate is unchanged.
    """
    # min_clear only prevents degenerate overlap with a clean pipe; labels come from the ghost flag
    """Append ghost fragments (marked spurious) to nodes/edges in place. Returns #fragments."""
    from scipy.spatial import cKDTree
    polys = [np.asarray(p, float) for p in gt_polys if len(p) >= 2]
    hosts = _straight_hosts(polys)
    if not hosts:
        return 0
    gt_pts = np.vstack([_densify(p) for p in polys])
    tree = cKDTree(gt_pts)
    nid = max((n["id"] for n in nodes), default=-1) + 1
    eid = max((e["id"] for e in edges), default=-1) + 1
    # Ghosts take a material from the real edges; all-UNK ghosts would make material a shortcut.
    real_mats = [e.get("material") for e in edges
                 if not e.get("ghost") and str(e.get("material", "UNK")).upper() != "UNK"]
    n_added = 0
    # Ghosts concentrate near parallel pipes: hosts with a parallel neighbour (within 35 cm,
    # under 20 deg) get 3x weight. The total rate is unchanged.
    if depth_weight is not None:
        from .conf_lib import depth_bin as _dbin
        dz_typ = float(np.median(np.asarray(bundle_lib)[:, 1])) if (bundle_lib is not None and len(bundle_lib)) else 0.10
        depth_weight = np.asarray(depth_weight, float)
    if len(hosts) > 1:
        w = []
        for h in hosts:
            u = h[-1] - h[0]; u = u / (np.linalg.norm(u) + 1e-9)
            par = False
            for q in polys:
                if q is h or len(q) < 2:
                    continue
                v = q[-1] - q[0]; nv = float(np.linalg.norm(v))
                if nv < 0.3 or abs(float(np.dot(u, v / nv))) < 0.94:
                    continue
                if float(np.min(np.linalg.norm(q[:, None, :] - h[None, ::5, :], axis=-1))) < 0.35:
                    par = True
                    break
            wh = 3.0 if par else 1.0
            if depth_weight is not None:          # ghost depth ~ host depth + typical dz
                wh *= float(depth_weight[_dbin(float(h[:, 0].mean()) + dz_typ)])
            w.append(wh)
        w = np.asarray(w) / np.sum(w)
        order = rng.choice(len(hosts), size=len(hosts), replace=False, p=w)
        hosts = [hosts[i] for i in order]
    else:
        rng.shuffle(hosts)
    for host in hosts[:max_bundles * 3]:                     # a few tries; clearance may reject
        if n_added >= max_bundles * 6 or rng.random() > p_bundle * severity:
            continue
        d = host[-1] - host[0]
        L = float(np.linalg.norm(d))
        u = d / L
        # horizontal perpendicular (ghost offsets sideways in the x-y plane, then down in z)
        perp = np.array([0.0, -u[2], u[1]])
        pn = float(np.linalg.norm(perp))
        if pn < 1e-6:
            continue
        perp /= pn
        side = 1.0 if rng.random() < 0.5 else -1.0
        mat = real_mats[int(rng.integers(len(real_mats)))] if real_mats else "UNK"
        if bundle_lib is not None and len(bundle_lib):
            # library row: [lat, dz, radius, fragment length, gap, span fraction, n fragments]
            row = bundle_lib[int(rng.integers(len(bundle_lib)))]
            lat0, dz, rad, flen0, gap0, span_frac, n_fr = [float(x) for x in row[:7]]
            lat = lat0 * rng.uniform(0.85, 1.15) * side
            dz = max(0.03, dz * rng.uniform(0.85, 1.15))
            rad = float(np.clip(rad * rng.uniform(0.85, 1.15), 0.004, 0.05))
            flen0 = float(np.clip(flen0, 0.05, 0.35)); gap0 = float(np.clip(gap0, 0.02, 0.25))
            span_len = float(np.clip(span_frac, 0.15, 1.0)) * L
            span0 = rng.uniform(0.0, max(1e-6, L - span_len)); span1 = span0 + span_len
            n_cap = int(np.clip(round(n_fr * 1.5), 1, 24))
        else:
            lat = rng.uniform(0.08, 0.20) * side             # measured ~12 cm
            dz = rng.uniform(0.06, 0.15)                     # measured ~+10 cm (deeper)
            span0 = rng.uniform(0.05, 0.25)
            span1 = span0 + rng.uniform(0.4, 0.9) * (L - span0)
            rad = rng.uniform(0.55, 0.8) * 0.02              # measured x0.68
            flen0, gap0, n_cap = 0.13, 0.07, 24
        s = span0
        placed = 0
        while s < span1 and placed < n_cap:
            fl = max(0.04, rng.normal(flen0, 0.3 * flen0))
            a = host[0] + (s) * u + lat * perp
            b = host[0] + min(s + fl, span1) * u + lat * perp
            jitter = rng.normal(0, 0.008, 3); jitter2 = rng.normal(0, 0.008, 3)
            a = a + jitter; b = b + jitter2
            a[0] = float(np.clip(a[0] + dz, 0.01, zmax - 0.005))   # (z,y,x): deeper = +z
            b[0] = float(np.clip(b[0] + dz, 0.01, zmax - 0.005))
            s += fl + max(0.02, rng.normal(gap0, 0.4 * gap0))
            if np.linalg.norm(b - a) < 0.05:
                continue
            # both ends and the middle must clear every clean polyline
            probe = np.stack([a, (a + b) / 2, b])
            if float(tree.query(probe)[0].min()) < min_clear:
                continue
            seg_len = float(np.linalg.norm(b - a))
            if conf_lib is not None:
                # at least min_clear from GT, so a ghost always falls in the false bucket
                conf, p_low = conf_lib.sample("false", float((a[0] + b[0]) / 2), seg_len, rng)
            else:
                conf = float(rng.uniform(0.4, 0.7))          # imaging gives ghosts real-looking confidence
                p_low = None
            for pp in (a, b):
                nodes.append({"id": nid, "pos": [float(x) for x in pp], "node_kind": "ENDPOINT",
                              "degree": 1, "radius_at_node": rad, "depth": float(pp[0]),
                              "incident_dirs": [], "angle_descriptor": [0.0] * 12,
                              "material_at_node": mat, "confidence": conf, "observed": True,
                              "frontier": False, "spurious": True})
                nid += 1
            ge = {"id": eid, "u": nid - 2, "v": nid - 1, "exists": True,
                  "polyline": [a.tolist(), b.tolist()],
                  "radius_profile": [rad, rad],
                  "depth_profile": [float(a[0]), float(b[0])], "material": mat,
                  "length": seg_len, "curvature_max": 0.0,
                  "parallel_group": -1, "confidence": conf, "observed": True,
                  "frontier": False, "spurious": True, "ghost": True}
            if p_low is not None:
                ge["p_low"] = p_low
            edges.append(ge)
            eid += 1
            placed += 1
            n_added += 1
    return n_added


# Ghost geometry library (written by ghost_calibrate.py) and library-driven injection.
LEN_EDGES = np.array([0.0, 0.10, 0.30, np.inf])     # m; length bins
CATS = ("below", "parallel", "other")
CAT_CN = ("below echo", "parallel offset", "other")
BELOW_LAT, BELOW_DZ = 0.03, -0.06          # below echo: lat < 3 cm and >= 6 cm deeper than the parent
PAR_LAT, PAR_DZ = (0.06, 0.20), 0.04       # parallel offset: lat 6-20 cm, |dz| < 4 cm
DEFAULT_GHOST_LIB = Path(__file__).resolve().parents[2] / "checkpoints" / "corruption" / "ghost_lib.npz"
MIN_D3 = 0.035                              # m; min median 3D distance from a ghost to GT (outside the 3 cm match band)


def len_bin(L: float) -> int:
    return int(np.clip(np.searchsorted(LEN_EDGES, L, side="right") - 1, 0, len(LEN_EDGES) - 2))


def categorize(lat: float, dz: float) -> int:
    """0 below echo / 1 parallel offset / 2 other; lat = horizontal offset, dz = parent z - edge z (< 0 is deeper)."""
    if lat < BELOW_LAT and dz <= BELOW_DZ:
        return 0
    if PAR_LAT[0] <= lat <= PAR_LAT[1] and abs(dz) < PAR_DZ:
        return 1
    return 2


def _poly_len(p) -> float:
    p = np.asarray(p, float)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) > 1 else 0.0


def _dense_step(pl, step: float) -> np.ndarray:
    """Densify each segment at `step` spacing, excluding segment end points (as conf_lib.densify)."""
    p = np.asarray(pl, float)
    if len(p) < 2:
        return p.reshape(-1, 3)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    o = []
    for i, L in enumerate(seg):
        n = max(int(L / step), 1)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        o.append(p[i] + t * (p[i + 1] - p[i]))
    return np.concatenate(o) if o else np.zeros((0, 3))


class GTIndex:
    """Dense-point index of GT pipes in the box for parent lookup and false-edge geometry.

    gt_full_polys (optional, full GT including the halo) is used only by label().
    """

    def __init__(self, gt_box_polys, gt_full_polys=None, match_tol: float = 0.03):
        from scipy.spatial import cKDTree
        self.tol = match_tol
        self.full_tree = None
        if gt_full_polys is not None:
            pts = [_dense_step(p, 0.005) for p in gt_full_polys if len(p) >= 2]
            self.full_tree = cKDTree(np.concatenate(pts)) if pts else None
        self.box = [np.asarray(p, float) for p in gt_box_polys if len(p) >= 2]
        self.box_len = np.array([_poly_len(p) for p in self.box])
        dens, pid = [], []
        for i, p in enumerate(self.box):
            d = _dense_step(p, 0.02)
            dens.append(d); pid.append(np.full(len(d), i))
        self.dense = dens
        self.all_tree = cKDTree(np.concatenate(dens)) if dens else None
        self.all_pid = np.concatenate(pid) if pid else np.zeros(0, int)
        self._trees = {}

    def total_len(self) -> float:
        return float(self.box_len.sum())

    def _tree(self, i):
        from scipy.spatial import cKDTree
        if i not in self._trees:
            self._trees[i] = cKDTree(self.dense[i])
        return self._trees[i]

    def label(self, pl):
        """('true'|'partial'|'false', gt_frac), same rule as conf_lib.label_of."""
        if self.full_tree is None:
            return "false", 0.0
        d = _dense_step(pl, 0.005)
        if not len(d):
            return "false", 0.0
        f = float(np.mean(self.full_tree.query(d)[0] <= self.tol))
        return ("true" if f >= 0.9 else ("partial" if f >= 0.3 else "false")), f

    def geom(self, pl) -> dict | None:
        """Geometry relative to the parent pipe (most common nearest GT pipe): lat, dz, angle, len_ratio, cat."""
        pl = np.asarray(pl, float)
        if len(pl) < 2 or self.all_tree is None:
            return None
        d = _dense_step(pl, 0.005)
        if not len(d):
            return None
        _, ii = self.all_tree.query(d)
        parent = int(np.bincount(self.all_pid[ii]).argmax())
        t = self._tree(parent); P = self.dense[parent]
        dist, jj = t.query(d)
        near = P[jj]
        lat = float(np.median(np.linalg.norm((near - d)[:, 1:], axis=1)))
        dz = float(np.median(near[:, 0] - d[:, 0]))
        mid = d[len(d) // 2]
        j = int(t.query(mid)[1]); k = min(j, len(P) - 2)
        tg = P[k + 1, 1:] - P[k, 1:]; tn = np.linalg.norm(tg)
        ch = pl[-1, 1:] - pl[0, 1:]; cn = np.linalg.norm(ch)
        ang = float(np.arccos(np.clip(abs(np.dot(tg, ch)) / (tn * cn + 1e-12), 0, 1))) \
            if (tn > 1e-9 and cn > 1e-9) else 0.0
        L = _poly_len(pl)
        return {"parent": parent, "lat": lat, "dz": dz, "angle": ang, "length": L,
                "len_ratio": L / max(self.box_len[parent], 1e-6), "len_bin": len_bin(L),
                "cat": categorize(lat, dz), "depth": float(d[:, 0].mean()),
                "parent_len": float(self.box_len[parent]), "d3": float(np.median(dist))}


DZ_BIN_EDGES = np.array([-np.inf, -0.14, -0.10, -0.06, -0.03, 0.0, 0.03, 0.06, 0.10, np.inf])
LEN_SPLIT = 0.20            # m; short/long split for false edges


def joint_bin(dz, length, edges=DZ_BIN_EDGES) -> int:
    """Joint bin = dz bin x length class (short < 20 cm, long >= 20 cm).

    Binning by dz alone lets an excess of short fragments cancel a shortage of long false edges,
    so short ones are thinned and long ones injected separately.
    """
    b = int(np.clip(np.searchsorted(edges, dz, side="right") - 1, 0, len(edges) - 2))
    return b * 2 + int(length >= LEN_SPLIT)


class GhostLib:
    """Ghost library: per false edge (lat, dz, angle, len_ratio, length, len_bin, cat), per-category
    injection rate per metre of GT, thinning probabilities and dz-bin sampling weights.

    Only the residual (observed minus existing synthetic) is injected, so rows are reweighted toward
    the dz bins the synthetic data lacks; sampling the observed marginal would overfill shallow bins.
    """

    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.lat = d["lat"].astype(float); self.dz = d["dz"].astype(float)
        self.angle = d["angle"].astype(float); self.len_ratio = d["len_ratio"].astype(float)
        self.length = d["length"].astype(float); self.len_bin = d["len_bin"].astype(int)
        self.cat = d["cat"].astype(int)
        self.rate = d["rate_per_m"].astype(float)
        self.inject_rate = d["inject_rate_per_m"].astype(float) if "inject_rate_per_m" in d else self.rate.copy()
        # thin_prob: (3, 2B) per category x dz bin x length class; a (3,) array is broadcast
        tp = d["thin_prob"].astype(float) if "thin_prob" in d else np.zeros(3)
        self.thin_prob = tp if tp.ndim == 2 else np.repeat(tp[:, None], 2 * (len(DZ_BIN_EDGES) - 1), 1)
        self.idx = [np.flatnonzero(self.cat == c) for c in range(3)]
        self.dz_typ = np.array([float(np.median(self.dz[i])) if len(i) else 0.0 for i in self.idx])
        self.n = len(self.lat)
        self.edges = d["dz_bin_edges"].astype(float) if "dz_bin_edges" in d else DZ_BIN_EDGES
        w = d["dz_bin_w"].astype(float) if "dz_bin_w" in d else None
        nb = 2 * (len(self.edges) - 1)
        self.p = []                       # per-category row probabilities, None = uniform
        for c in range(3):
            i = self.idx[c]
            if not len(i) or w is None or w.shape[1] != nb or not np.isfinite(w[c]).all() or w[c].sum() <= 0:
                self.p.append(None); continue
            b = np.array([joint_bin(self.dz[k], self.length[k], self.edges) for k in i])
            cnt = np.bincount(b, minlength=nb).astype(float)
            pr = np.where(cnt[b] > 0, w[c][b] / np.maximum(cnt[b], 1.0), 0.0)
            self.p.append(pr / pr.sum() if pr.sum() > 0 else None)

    def thin_p(self, c: int, dz: float, length: float) -> float:
        b = min(joint_bin(dz, length, self.edges), self.thin_prob.shape[1] - 1)
        return float(self.thin_prob[c, b])

    def sample(self, c: int, rng):
        i = self.idx[c]
        if not len(i):
            return None
        j = int(rng.choice(i, p=self.p[c])) if self.p[c] is not None else int(i[rng.integers(len(i))])
        return (self.lat[j], self.dz[j], self.angle[j], self.len_ratio[j], self.length[j],
                int(self.len_bin[j]))


_GLIB: dict = {}
_GWARN = {"v": False}


def load_ghost_lib(path=None):
    """Load from $CORR_GHOST_LIB, else `path`, else the default; None (warned once) if missing."""
    p = Path(os.environ.get("CORR_GHOST_LIB") or path or DEFAULT_GHOST_LIB)
    key = str(p)
    if key in _GLIB:
        return _GLIB[key]
    if not p.exists():
        if not _GWARN["v"]:
            print(f"[ghost] warning: ghost library not found {p}; falling back to add_ghost_bundles", flush=True)
            _GWARN["v"] = True
        _GLIB[key] = None
        return None
    _GLIB[key] = GhostLib(p)
    return _GLIB[key]


def _resample_n(p: np.ndarray, n: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(p[:1], n, axis=0)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], axis=1)


def _is_floating_false(e, node_of) -> bool:
    """Floating false edge: spurious, not a ghost, with spurious ENDPOINT nodes at both ends."""
    if not e.get("spurious") or e.get("ghost"):
        return False
    u, v = node_of.get(e["u"]), node_of.get(e["v"])
    if u is None or v is None:
        return False
    return bool(u.get("spurious")) and bool(v.get("spurious")) \
        and str(u.get("node_kind", "")).upper() == "ENDPOINT" \
        and str(v.get("node_kind", "")).upper() == "ENDPOINT"


def thin_floating_false(nodes: list, edges: list, idx: GTIndex, lib: GhostLib, rng) -> int:
    """Thin floating false edges from the other injectors by category; returns the number removed."""
    if not np.any(lib.thin_prob > 0):
        return 0
    node_of = {n["id"]: n for n in nodes}
    drop = []
    for e in edges:
        if not _is_floating_false(e, node_of):
            continue
        g = idx.geom(e["polyline"])
        if g is None:
            continue
        if rng.random() < lib.thin_p(g["cat"], g["dz"], g["length"]):
            drop.append(e)
    if not drop:
        return 0
    dropped = {id(e) for e in drop}
    edges[:] = [e for e in edges if id(e) not in dropped]
    used = {e["u"] for e in edges} | {e["v"] for e in edges}
    nodes[:] = [n for n in nodes if n["id"] in used or not n.get("spurious")]
    return len(drop)


def add_ghost_echoes(nodes: list, edges: list, gt_polys, rng, lib: GhostLib, *,
                     severity: float = 1.0, rate_scale: float = 1.0, box=(0.24, 4.16, 4.16),
                     depth_weight=None, conf_lib=None, thin: bool = True) -> int:
    """Inject library-sampled ghost echoes into nodes/edges in place; returns the number added.

    Per category c, n_c ~ Poisson(inject_rate[c] * GT length * severity * rate_scale). Each ghost
    copies a stretch of a host pipe, rotates it by +-angle in plan, shifts it by +-lat sideways and
    by -dz in depth, and is retried if it leaves the box or lies closer than MIN_D3 to GT.
    """
    polys = [np.asarray(p, float) for p in gt_polys if len(p) >= 2]
    if not polys:
        return 0
    idx = GTIndex(polys)
    if thin:
        thin_floating_false(nodes, edges, idx, lib, rng)
    gt_len = idx.total_len()
    if gt_len <= 0:
        return 0
    zmax, ymax, xmax = box
    nid = max((n["id"] for n in nodes), default=-1) + 1
    eid = max((e["id"] for e in edges), default=-1) + 1
    real_mats = [e.get("material") for e in edges
                 if not e.get("ghost") and str(e.get("material", "UNK")).upper() != "UNK"]
    host_len = idx.box_len
    host_z = np.array([p[:, 0].mean() for p in polys])
    if depth_weight is not None:
        depth_weight = np.asarray(depth_weight, float)

    def _dw(z):
        if depth_weight is None:
            return 1.0
        b = int(np.clip(np.searchsorted([0.06, 0.12, 0.18], z, side="right"), 0, len(depth_weight) - 1))
        return float(depth_weight[b])

    n_added = 0
    for c in range(3):
        lam = float(lib.inject_rate[c]) * gt_len * max(0.0, severity) * rate_scale
        n_c = int(rng.poisson(lam)) if lam > 0 else 0
        if n_c == 0 or not len(lib.idx[c]):
            continue
        w = host_len * np.array([_dw(z - lib.dz_typ[c]) for z in host_z])
        w = w / w.sum() if w.sum() > 0 else None
        placed, tries = 0, 0
        while placed < n_c and tries < n_c * 6:
            tries += 1
            hi = int(rng.choice(len(polys), p=w)) if w is not None else int(rng.integers(len(polys)))
            row = lib.sample(c, rng)
            if row is None:
                break
            lat, dz, ang, lr, L_abs, lb = row
            HL = float(host_len[hi])
            lo, hi_ = LEN_EDGES[lb], LEN_EDGES[lb + 1]
            L = float(np.clip(lr * HL, max(lo, 0.03), min(hi_, HL, 2.0) if np.isfinite(hi_) else min(HL, 2.0)))
            if L < 0.03 or L > HL + 1e-6:
                continue
            hd = idx.dense[hi]
            if len(hd) < 2:
                continue
            s0 = float(rng.uniform(0.0, max(0.0, HL - L)))
            i0 = int(s0 / 0.02); n_pts = max(2, int(round(L / 0.02)) + 1)
            seg = hd[i0:i0 + n_pts]
            if len(seg) < 2:
                continue
            seg = _resample_n(seg, max(3, min(int(L / 0.03) + 1, 80)))
            pts = seg.copy()
            # rotate in plan about the segment centre
            ctr = pts[:, 1:].mean(0)
            th = float(ang) * (1.0 if rng.random() < 0.5 else -1.0)
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            pts[:, 1:] = ctr + (pts[:, 1:] - ctr) @ R.T
            # sideways shift plus a detrended random-walk wiggle
            ch = pts[-1, 1:] - pts[0, 1:]; cn = np.linalg.norm(ch)
            t2 = ch / cn if cn > 1e-9 else np.array([1.0, 0.0])
            perp = np.array([-t2[1], t2[0]])
            side = 1.0 if rng.random() < 0.5 else -1.0
            wig = np.cumsum(rng.normal(0, 0.004, len(pts))); wig -= np.linspace(0, wig[-1], len(pts))
            lat_j = max(0.0, float(lat) * rng.uniform(0.85, 1.15))
            pts[:, 1:] += (side * lat_j + wig)[:, None] * perp[None, :]
            # depth = parent z - dz (dz < 0 is deeper) plus 3 mm jitter
            pts[:, 0] = seg[:, 0] - float(dz) * rng.uniform(0.9, 1.1) + rng.normal(0, 0.003, len(pts))
            if (pts[:, 0].min() < 0.01 or pts[:, 0].max() > zmax - 0.005
                    or pts[:, 1].min() < 0 or pts[:, 1].max() > ymax
                    or pts[:, 2].min() < 0 or pts[:, 2].max() > xmax):
                continue
            d3 = float(np.median(idx.all_tree.query(_dense_step(pts, 0.01))[0]))
            if d3 < MIN_D3:
                continue
            seg_len = _poly_len(pts)
            if seg_len < 0.02:
                continue
            mat = real_mats[int(rng.integers(len(real_mats)))] if real_mats else "UNK"
            rad = 0.02
            if conf_lib is not None:
                conf, p_low = conf_lib.sample("false", float(pts[:, 0].mean()), seg_len, rng)
            else:
                conf, p_low = float(rng.uniform(0.4, 0.7)), None
            for pp in (pts[0], pts[-1]):
                nodes.append({"id": nid, "pos": [float(x) for x in pp], "node_kind": "ENDPOINT",
                              "degree": 1, "radius_at_node": rad, "depth": float(pp[0]),
                              "incident_dirs": [], "angle_descriptor": [0.0] * 12,
                              "material_at_node": mat, "confidence": conf, "observed": True,
                              "frontier": False, "spurious": True})
                nid += 1
            ge = {"id": eid, "u": nid - 2, "v": nid - 1, "exists": True,
                  "polyline": [[float(x) for x in q] for q in pts],
                  "radius_profile": [rad] * len(pts),
                  "depth_profile": [float(q[0]) for q in pts], "material": mat,
                  "length": seg_len, "curvature_max": 0.0,
                  "parallel_group": -1, "confidence": conf, "observed": True,
                  "frontier": False, "spurious": True, "ghost": True, "ghost_cat": CATS[c]}
            if p_low is not None:
                ge["p_low"] = p_low
            edges.append(ge)
            eid += 1
            placed += 1
            n_added += 1
    return n_added
