"""Graph Refiner completion stage (Completer): BEV rasterization of graphs and training targets.

The lateral plane is a 5 mm grid (800 x 800 over 4 m) and depth is folded into 24 channels of 1 cm.
Target (26,800,800): clean centerline x24, clean junction, deletion.
"""
from __future__ import annotations

import os

from pathlib import Path
import numpy as np

VOXL = 0.005                  # lateral pixel, m
NL = 800                      # [0,4] m
NZ = 24                       # 24 depth bins of 1 cm
ZBIN = 0.01
# Default input (30 channels): occupancy x24, junction, radius, tangent sin, tangent cos, confidence, p_low
IN_CH_V1 = NZ + 4             # base input without the confidence/p_low planes
IN_CH = NZ + 6
OUT_CH = NZ + 2
CH_CONF = NZ + 4
CH_PLOW = NZ + 5

# Lean layout (27 channels): drops the radius and tangent planes, which the network did not use
# in ablation. The confidence plane is kept because apply_bev's per-pixel deletion threshold reads it.
IN_CH_LEAN = NZ + 3           # 24 occupancy + junction + confidence + p_low
CH_JUNC_LEAN = NZ             # 24
CH_CONF_LEAN = NZ + 1         # 25
CH_PLOW_LEAN = NZ + 2         # 26
# 30 -> 27 channel map, used to crop first-layer weights for --init
LEAN_FROM_FULL = list(range(NZ + 1)) + [CH_CONF, CH_PLOW]
assert len(LEAN_FROM_FULL) == IN_CH_LEAN

# Topo layout (30 channels): the lean 27 channels plus three topology planes. A real pipe can only
# end at another pipe or at the survey border, so dangling ends far from the border are illegal.
#   27 endpoint proximity exp(-d/END_TAU), d = BEV distance to the nearest degree-1 endpoint
#   28 distance to the canvas border, clip(d/BND_SCALE, 0, 1), which gives the conv absolute position
#   29 like 27 but only from endpoints farther than EDGE_OK from the border
# The planes use only polyline end geometry, so synthetic and predicted graphs are treated alike.
IN_CH_TOPO = NZ + 6
CH_JUNC_TOPO = NZ             # 24
CH_CONF_TOPO = CH_CONF_LEAN   # 25
CH_PLOW_TOPO = CH_PLOW_LEAN   # 26
CH_END_TOPO = NZ + 3          # 27
CH_BND_TOPO = NZ + 4          # 28
CH_ILL_TOPO = NZ + 5          # 29
END_TAU = 0.25                # m, decay length of the endpoint field (typical gaps are 10-80 cm)
BND_SCALE = 0.25              # m, border distance saturates to 1 beyond this
EDGE_OK = 0.12                # m, endpoints this close to the border are legal (pipe leaves the survey)
END_TOL = 0.02                # m, endpoint clustering radius
# Default -> topo first-layer init: copy the 27 shared channels, start the 3 new planes at zero.
TOPO_FROM_FULL = LEAN_FROM_FULL


def ch_conf(lean: bool = False, topo: bool = False) -> int:
    """Channel index of the confidence plane for a layout."""
    return CH_CONF_LEAN if (lean or topo) else CH_CONF


def ch_plow(lean: bool = False, topo: bool = False) -> int:
    return CH_PLOW_LEAN if (lean or topo) else CH_PLOW


def _densify(pl, step=0.004):
    pl = np.asarray(pl, float)
    if len(pl) < 2:
        return pl
    out = [pl[0]]
    for i in range(len(pl) - 1):
        L = np.linalg.norm(pl[i + 1] - pl[i]); n = max(1, int(L / step))
        for k in range(1, n + 1):
            out.append(pl[i] + (k / n) * (pl[i + 1] - pl[i]))
    return np.asarray(out)


def _idx(dp):
    """World (z,y,x) in m -> (zbin, iy, ix), clipped to the grid."""
    z = np.clip((dp[:, 0] / ZBIN).astype(int), 0, NZ - 1)
    y = np.clip((dp[:, 1] / VOXL).astype(int), 0, NL - 1)
    x = np.clip((dp[:, 2] / VOXL).astype(int), 0, NL - 1)
    return z, y, x


def _stamp_plane(plane, iy, ix, r=1):
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            y = np.clip(iy + dy, 0, NL - 1); x = np.clip(ix + dx, 0, NL - 1)
            plane[y, x] = 1.0


def _stamp_max(plane, iy, ix, val, r=1):
    """Stamp a scalar along a stroke (+-r pixels), keeping the max where strokes overlap."""
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            y = np.clip(iy + dy, 0, NL - 1); x = np.clip(ix + dx, 0, NL - 1)
            plane[y, x] = np.maximum(plane[y, x], val)


def _paint(vol, z, iy, ix, r=1):
    """Stamp points into an occupancy volume (NZ,NL,NL), +-r pixels laterally and +-1 depth bin."""
    for dz in (-1, 0, 1):
        zz = np.clip(z + dz, 0, NZ - 1)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                y = np.clip(iy + dy, 0, NL - 1); x = np.clip(ix + dx, 0, NL - 1)
                vol[zz, y, x] = 1.0


def graph_polys(graph):
    """Yield (polyline, mean radius, confidence, p_low) per edge.

    Missing confidence defaults to 1.0 and missing p_low to the confidence. Synthetic-only flags
    such as spurious or ghost are never read."""
    for e in graph.get("edges", []):
        pl = e.get("polyline")
        if pl and len(pl) >= 2:
            c = e.get("confidence")
            c = 1.0 if c is None else float(np.clip(c, 0.0, 1.0))
            p = e.get("p_low")
            p = c if p is None else float(np.clip(p, 0.0, 1.0))
            yield (np.asarray(pl, float),
                   float(np.mean(e.get("radius_profile") or [0.02])), c, p)


def deg1_endpoints(graph, tol: float = END_TOL) -> np.ndarray:
    """Graph -> (M,3) world positions of degree-1 (dangling) endpoints.

    Degree comes from clustering polyline ends within tol, not from u/v or node kinds, so it
    behaves the same on synthetic and predicted graphs."""
    pe = _poly_edges(graph)
    if not pe:
        return np.zeros((0, 3))
    ends = np.asarray([[pl[0], pl[-1]] for _, pl in pe], float).reshape(-1, 3)
    from scipy.spatial import cKDTree
    tree = cKDTree(ends)
    deg = np.asarray([len(tree.query_ball_point(q, tol)) for q in ends])   # includes itself
    return ends[deg == 1]


def _edge_dist(pts: np.ndarray) -> np.ndarray:
    """World points (M,3) -> lateral distance to the canvas border in m (negative outside)."""
    W = NL * VOXL
    return np.minimum(np.minimum(pts[:, 1], W - pts[:, 1]),
                      np.minimum(pts[:, 2], W - pts[:, 2]))


def topo_planes(graph) -> np.ndarray:
    """Graph -> (3,NL,NL) topology planes: endpoint proximity, border distance, illegal endpoint proximity."""
    from scipy.ndimage import distance_transform_edt
    p = np.zeros((3, NL, NL), np.float32)
    ax = (np.arange(NL, dtype=np.float32) + 0.5) * VOXL
    import os as _os
    _mapm = float(_os.environ.get("TCN_MAP_M", NL * VOXL))   # survey side length in m (2.0 for 2 m surveys)
    d1 = np.minimum(ax, _mapm - ax)
    p[1] = np.clip(np.minimum(d1[:, None], d1[None, :]) / BND_SCALE, 0.0, 1.0)
    ends = deg1_endpoints(graph)
    if len(ends) == 0:
        return p
    de = _edge_dist(ends)
    iy = np.clip((ends[:, 1] / VOXL).astype(int), 0, NL - 1)
    ix = np.clip((ends[:, 2] / VOXL).astype(int), 0, NL - 1)
    seed = np.zeros((NL, NL), bool); seed[iy, ix] = True
    p[0] = np.exp(-distance_transform_edt(~seed, sampling=VOXL) / END_TAU)
    ill = de > EDGE_OK
    if ill.any():
        s2 = np.zeros((NL, NL), bool); s2[iy[ill], ix[ill]] = True
        p[2] = np.exp(-distance_transform_edt(~s2, sampling=VOXL) / END_TAU)
    return p


def rasterize_bev_input(graph, lean: bool = False, topo: bool = False) -> np.ndarray:
    """Graph -> BEV input (IN_CH,NL,NL), (IN_CH_LEAN,NL,NL) if lean, or (IN_CH_TOPO,NL,NL) if topo.

    The first 27 topo channels equal the lean layout; topo takes precedence over lean."""
    if topo:
        lean = True
    n_ch = (IN_CH_TOPO if topo else IN_CH_LEAN) if lean else IN_CH
    c_junc = CH_JUNC_LEAN if lean else NZ
    c_conf = CH_CONF_LEAN if lean else CH_CONF
    c_plow = CH_PLOW_LEAN if lean else CH_PLOW
    x = np.zeros((n_ch, NL, NL), np.float32)
    occ = x[:NZ]
    for pl, r, c, p_low in graph_polys(graph):
        dp = _densify(pl)
        z, iy, ix = _idx(dp)
        _paint(occ, z, iy, ix, 1)
        if not lean:
            t = np.gradient(dp, axis=0)
            n = np.maximum(np.linalg.norm(t[:, 1:], axis=1, keepdims=True), 1e-9)
            ty, tx = t[:, 1] / n[:, 0], t[:, 2] / n[:, 0]
            x[NZ + 1, iy, ix] = min(r / 0.05, 1.0)
            x[NZ + 2, iy, ix] = ty
            x[NZ + 3, iy, ix] = tx
        _stamp_max(x[c_conf], iy, ix, c, 1)
        _stamp_max(x[c_plow], iy, ix, p_low, 1)
    juncs = [np.asarray(n["pos"], float) for n in graph.get("nodes", [])
             if str(n.get("node_kind", "")).lower() == "junction"]
    for p in juncs:
        _stamp_plane(x[c_junc], np.array([int(p[1] / VOXL)]),
                     np.array([int(p[2] / VOXL)]), 2)
    if topo:
        x[CH_END_TOPO:CH_END_TOPO + 3] = topo_planes(graph)
    return x


def rasterize_bev_clean(clean) -> np.ndarray:
    """Clean [(polyline, r)] -> (NZ+1,NL,NL): centerline per depth bin + junction plane."""
    y = np.zeros((NZ + 1, NL, NL), np.float32)
    ends = []
    for pl, r in clean:
        dp = _densify(np.asarray(pl, float))
        z, iy, ix = _idx(dp)
        _paint(y[:NZ], z, iy, ix, 1)
        ends.append(np.asarray(pl, float)[0]); ends.append(np.asarray(pl, float)[-1])
    if ends:
        ends = np.asarray(ends); used = np.zeros(len(ends), bool)
        for i in range(len(ends)):
            if used[i]:
                continue
            grp = np.where(np.linalg.norm(ends - ends[i], axis=1) < 0.02)[0]
            used[grp] = True
            if len(grp) >= 3:
                _stamp_plane(y[NZ], np.array([int(ends[i][1] / VOXL)]),
                             np.array([int(ends[i][2] / VOXL)]), 2)
    return y


DEL_D0, DEL_D1 = 0.01, 0.04   # soft deletion target: 0 below 1 cm from the clean line, 1 beyond 4 cm

# Spur pixels get extra weight on the deletion head (train_bev --spur-w): removing short dangling
# spurs helps the metrics more than closing gaps. The test reads only polylines, never synthetic
# labels such as spurious or ghost, which do not exist on predicted surveys.
SPUR_LEN = 0.50               # m, maximum spur length
SPUR_TOL = 0.02               # m, endpoint clustering radius


def _poly_edges(graph):
    """[(edge index, polyline)] for edges with at least 2 points."""
    out = []
    for i, e in enumerate(graph.get("edges", [])):
        pl = e.get("polyline")
        if pl and len(pl) >= 2:
            out.append((i, np.asarray(pl, float)))
    return out


def spur_edge_flags(graph, maxlen=SPUR_LEN, tol=SPUR_TOL) -> np.ndarray:
    """Bool per edge: arc length < maxlen and at least one dangling end (degree from end clustering)."""
    flags = np.zeros(len(graph.get("edges", [])), bool)
    pe = _poly_edges(graph)
    if not pe:
        return flags
    ends = np.asarray([[pl[0], pl[-1]] for _, pl in pe], float).reshape(-1, 3)   # (2E,3)
    from scipy.spatial import cKDTree
    tree = cKDTree(ends)
    deg = np.asarray([len(tree.query_ball_point(q, tol)) for q in ends])   # includes itself
    for k, (i, pl) in enumerate(pe):
        L = float(np.sum(np.linalg.norm(np.diff(pl, axis=0), axis=1)))
        if L < maxlen and (deg[2 * k] == 1 or deg[2 * k + 1] == 1):
            flags[i] = True
    return flags


def build_targets_bev(item, soft_del=True, spur_w=1.0) -> dict:
    """Pool item -> training targets y (26ch), mask m, gap weight w, confidence c, occupancy occ, spur weight wd.

    dropout/gap_end segments are masked out (m=0) and gap/cut segments >= 10 cm are marked in w.
    With soft_del the deletion target ramps with distance from the clean line, so slightly offset
    strokes are moved rather than deleted. wd is (1,1,1) ones when spur_w <= 1."""
    yc = rasterize_bev_clean(item["clean"])
    occ = np.zeros((NL, NL), np.float32)
    cpl = np.zeros((NL, NL), np.float32)
    for pl, r, c, _ in graph_polys(item["noisy"]):
        dp = _densify(pl); _, iy, ix = _idx(dp)
        _stamp_plane(occ, iy, ix, 1)
        _stamp_max(cpl, iy, ix, c, 1)
    clean_bev = yc[:NZ].max(0) > 0.5
    import scipy.ndimage as ndi
    if soft_del:
        if clean_bev.any():
            d = ndi.distance_transform_edt(~clean_bev, sampling=VOXL)   # distance to clean line, m
        else:
            d = np.full((NL, NL), np.inf)
        y_del = (occ * np.clip((d - DEL_D0) / (DEL_D1 - DEL_D0), 0.0, 1.0)).astype(np.float32)
    else:
        y_del = np.clip(occ - ndi.binary_dilation(clean_bev, iterations=3).astype(np.float32),
                        0, 1)
    m = np.ones((NL, NL), np.float32)
    w = np.zeros((NL, NL), np.float32)
    info = item.get("info") or {}
    for er in info.get("erased", []):
        pts = np.asarray(er.get("pts", []), float)
        if len(pts) < 2:
            continue
        _, iy, ix = _idx(pts)
        if er["kind"] in ("dropout", "gap_end"):
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    m[np.clip(iy + dy, 0, NL - 1), np.clip(ix + dx, 0, NL - 1)] = 0.0
        elif er["kind"] in ("gap", "cut"):
            L = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
            if L >= 0.10:
                _stamp_plane(w, iy, ix, 2)
    if spur_w > 1.0:
        wd = np.ones((NL, NL), np.float32)
        for e, is_spur in zip(item["noisy"].get("edges", []), spur_edge_flags(item["noisy"])):
            if not is_spur:
                continue
            dp = _densify(np.asarray(e["polyline"], float)); _, iy, ix = _idx(dp)
            _stamp_max(wd, iy, ix, float(spur_w), 1)
        wd = wd[None]
    else:
        wd = np.ones((1, 1, 1), np.float32)
    y = np.concatenate([yc, y_del[None]], 0)
    return {"y": y, "m": m[None], "w": w[None], "c": cpl[None], "occ": occ[None],
            "wd": wd}


def bev_to_mask(out_sig: np.ndarray, del_suppress=True) -> np.ndarray:
    """Sigmoid output (26,800,800) -> (48,800,800) occupancy on 5 mm voxels (depth bins doubled)."""
    cl = out_sig[:NZ].copy()
    if del_suppress:
        cl = cl * (1.0 - out_sig[NZ + 1][None])
    m = cl > 0.5
    return np.repeat(m, 2, axis=0)


# Field evidence variant (--v2/--field): fused field channels and a synthetic field for training
IN_CH_V2 = IN_CH + NZ          # +24 channels of the fused P(pipe) field
OUT_CH_V2 = OUT_CH + 3         # +3 terminal classes (bridge, delete, legal end)


def synth_field(item, rng=None) -> np.ndarray:
    """Synthetic fused field (NZ,NL,NL) for a corrupted item, matched to the statistics of fused fields.

    Kept pipes are about +-2 cm thick, most erased segments leave no trace, and clutter blobs are
    added. Survey items use survey_field instead."""
    from scipy.ndimage import distance_transform_edt
    rng = rng or np.random.default_rng(0)
    core = np.zeros((NZ, NL, NL), bool)
    for pl, r, *_ in graph_polys(item["noisy"]):
        z, iy, ix = _idx(_densify(pl))
        core[np.clip(z, 0, NZ-1), np.clip(iy, 0, NL-1), np.clip(ix, 0, NL-1)] = True
    # erased segments: most leave no trace, some leave a faint partial one
    faint = np.zeros((NZ, NL, NL), bool)
    for er in (item.get("info") or {}).get("erased", []):
        pts = np.asarray(er.get("pts", []), float)
        if len(pts) < 2 or rng.random() > 0.2:
            continue
        n = len(pts); L = max(2, int(n * rng.uniform(0.2, 1.0))); a = rng.integers(0, n - L + 1)
        z, iy, ix = _idx(_densify(pts[a:a + L]))
        faint[np.clip(z, 0, NZ-1), np.clip(iy, 0, NL-1), np.clip(ix, 0, NL-1)] = True
    def tube(mask, amp):
        # distance on a 1 cm lateral grid, then upsampled 2x; fine for pipes this thick
        if not mask.any():
            return np.zeros((NZ, NL, NL), np.float32)
        m2 = mask.reshape(NZ, NL // 2, 2, NL // 2, 2).any((2, 4))
        d = distance_transform_edt(~m2, sampling=(ZBIN * 100, 1.0, 1.0))  # cm
        prof = np.interp(d, [0.0, 1.0, 2.0, 3.0, 3.5], [1.0, 0.97, 0.55, 0.05, 0.0]).astype(np.float32)
        return np.repeat(np.repeat(prof, 2, axis=1), 2, axis=2) * amp
    f = tube(core, 1.0)
    f *= rng.uniform(0.95, 1.0)
    if faint.any():
        f = np.maximum(f, tube(faint, rng.uniform(0.15, 1.0)))
    # clutter: anisotropic Gaussian blobs
    for _ in range(rng.integers(25, 100)):
        zz = rng.integers(0, NZ); yy = rng.integers(4, NL - 4); xx = rng.integers(4, NL - 4)
        ry = rng.integers(1, 6); rx = rng.integers(1, 6); rz = rng.integers(0, 2)
        peak = 0.2 + 0.75 * rng.random() ** 2        # skewed low: median ~0.39, p90 ~0.8
        z0, z1 = max(zz - rz, 0), min(zz + rz + 1, NZ)
        y0, y1 = max(yy - ry, 0), min(yy + ry + 1, NL)
        x0, x1 = max(xx - rx, 0), min(xx + rx + 1, NL)
        gy = np.exp(-0.5 * ((np.arange(y0, y1) - yy) / max(ry / 1.5, 0.7)) ** 2)
        gx = np.exp(-0.5 * ((np.arange(x0, x1) - xx) / max(rx / 1.5, 0.7)) ** 2)
        blob = (peak * gy[:, None] * gx[None, :]).astype(np.float32)
        f[z0:z1, y0:y1, x0:x1] = np.maximum(f[z0:z1, y0:y1, x0:x1], blob[None])
    return np.clip(f, 0, 1)


def _paint_val(vol, z, iy, ix, val, r=1):
    for dz in (-1, 0, 1):
        zz = np.clip(z + dz, 0, NZ - 1)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                y = np.clip(iy + dy, 0, NL - 1); x = np.clip(ix + dx, 0, NL - 1)
                vol[zz, y, x] = np.maximum(vol[zz, y, x], val)
    return vol


# Fused occupancy fields of surveys; must come from the same Patch Reconstructor backbone as the
# graphs. Override with SW_OCC_DIR.
SW_OCC_DIR = os.environ.get("SW_OCC_DIR", "runs/sw/reconstructor/train/occ")


def _find_swocc(map_name: str) -> str:
    """Path of a map's sliding-window occupancy field.

    The suffix depends on the backbone (<map>_topofield_swocc.npz or <map>_<name>_swocc.npz)."""
    import glob as _glob
    exact = f"{SW_OCC_DIR}/{map_name}_topofield_swocc.npz"
    if Path(exact).exists():
        return exact
    cand = sorted(_glob.glob(f"{SW_OCC_DIR}/{map_name}_*_swocc.npz"))
    if not cand:
        raise FileNotFoundError(f"{SW_OCC_DIR} has no *_swocc.npz for {map_name}")
    return cand[0]


def survey_field(map_name: str) -> np.ndarray:
    """Fused field of a survey: (48,800,800) -> max over depth pairs -> (24,800,800)."""
    f = np.load(_find_swocc(map_name))["occ"].astype(np.float32)
    f = f[:, :NL, :NL]
    return f.reshape(NZ, 2, NL, NL).max(1)


def build_terminal_bev(item) -> np.ndarray:
    """Terminal class planes (3,NL,NL): [gap end to bridge, spurious end to delete, legal end].

    Labels exist only near noisy endpoints; the loss ignores unlabelled pixels."""
    t = np.zeros((3, NL, NL), np.float32)
    info = item.get("info") or {}
    gap_pts = []
    for er in info.get("erased", []):
        if er.get("kind") in ("gap", "cut") and er.get("pts"):
            q = np.asarray(er["pts"], float)
            gap_pts += [q[0], q[-1]]
    gap_pts = np.asarray(gap_pts).reshape(-1, 3)
    for e in item["noisy"].get("edges", []):
        pl = e.get("polyline")
        if not pl or len(pl) < 2:
            continue
        spur = bool(e.get("spurious") or e.get("ghost"))
        for p in (np.asarray(pl[0], float), np.asarray(pl[-1], float)):
            iy, ix = int(p[1] / VOXL), int(p[2] / VOXL)
            if spur:
                cls = 1
            elif len(gap_pts) and np.linalg.norm(gap_pts - p, axis=1).min() < 0.08:
                cls = 0
            else:
                cls = 2
            _stamp_plane(t[cls], np.array([iy]), np.array([ix]), 2)
    return t


# Self-occlusion pretraining samples (MAE style, cf. vessel reconnection arXiv 2404.10506): erase
# 1-4 segments of a clean graph; remaining edges get confidence/p_low drawn from the library of observed
# true edges, so the inputs carry no synthetic-only marks.
MASK_CONF_LIB = "checkpoints/corruption_injector/conf_lib.npz"   # the CORR_CONF_LIB env var takes precedence
_MASK_LIB: dict = {}


def _mask_lib():
    if "lib" not in _MASK_LIB:
        try:
            from topocognnet.corruption.conf_lib import load_conf_lib
            _MASK_LIB["lib"] = load_conf_lib(MASK_CONF_LIB)
        except Exception as ex:                     # library missing: fall back to c=1
            print(f"[mask_clean_item] confidence library unavailable ({ex}), using confidence 1.0", flush=True)
            _MASK_LIB["lib"] = None
    return _MASK_LIB["lib"]


def _cum_len(pl):
    seg = np.linalg.norm(np.diff(pl, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _slice_poly(pl, cum, s0, s1):
    """Sub-polyline over arc length [s0,s1], interpolated ends and original inner vertices."""
    s0 = max(0.0, s0); s1 = min(float(cum[-1]), s1)
    if s1 - s0 <= 1e-6:
        return None

    def at(s):
        i = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(cum) - 2))
        L = cum[i + 1] - cum[i]
        t = 0.0 if L <= 1e-12 else (s - cum[i]) / L
        return pl[i] + t * (pl[i + 1] - pl[i])
    mid = [pl[i] for i in range(len(pl)) if s0 + 1e-6 < cum[i] < s1 - 1e-6]
    return np.asarray([at(s0)] + mid + [at(s1)], float)


def mask_clean_item(item, rng, n_gaps=(1, 4), gap_len=(0.10, 0.80), p_long=0.10,
                    long_len=(1.0, 1.6), stub=0.05, p_end=0.3, jitter=0.006,
                    r_bias=0.002, r_vstd=0.0015, lib=None) -> dict:
    """item["clean"] = [(polyline, r)] -> self-occlusion sample with the structure of a pool item.

    Erases n_gaps segments (log-uniform gap_len, long_len with probability p_long), at an anchored
    end (border or junction) with probability p_end, otherwise mid-edge with stubs on both sides.
    Remaining pieces get a small shift, library confidence/p_low and a noisy radius. The erased
    parts are listed in info["erased"] with kind "gap"."""
    lib = _mask_lib() if lib is None else lib
    clean = [(np.asarray(pl, float), float(r)) for pl, r in item["clean"] if len(pl) >= 2]
    if not clean:
        return {"noisy": {"nodes": [], "edges": []}, "clean": item["clean"],
                "info": {"erased": []}, "mode": "mask", "severity": 0.0, "n_arms": 0}
    cums = [_cum_len(pl) for pl, _ in clean]
    tot = np.array([c[-1] for c in cums])
    # In-canvas arc range: clean polylines can extend past the canvas, and a gap outside it
    # would have no supervision
    box = np.zeros((len(clean), 2))
    for k, (pl, _) in enumerate(clean):
        dp = _densify(pl, 0.01); sd = _cum_len(dp)
        inb = np.all((dp[:, 1:] >= 0.0) & (dp[:, 1:] <= NL * VOXL), axis=1)
        box[k] = (sd[inb].min(), sd[inb].max()) if inb.any() else (0.0, 0.0)
    # anchored ends: at or near the border, or where >= 3 ends meet
    ends = np.asarray([p for pl, _ in clean for p in (pl[0], pl[-1])])
    anchored = []
    for k, (pl, _) in enumerate(clean):
        a = []
        for p in (pl[0], pl[-1]):
            edge_hit = bool(np.any((p[1:] < 0.05) | (p[1:] > NL * VOXL - 0.05)))
            junc = int(np.sum(np.linalg.norm(ends - p, axis=1) < 0.02)) >= 3
            a.append(edge_hit or junc)
        anchored.append(a)
    k_gaps = int(rng.integers(n_gaps[0], n_gaps[1] + 1))
    gaps = {i: [] for i in range(len(clean))}          # polyline -> [(s0,s1)]
    erased = []
    for _ in range(k_gaps):
        if rng.random() < p_long:
            L = float(rng.uniform(*long_len))
        else:
            L = float(np.exp(rng.uniform(np.log(gap_len[0]), np.log(gap_len[1]))))
        for _try in range(12):
            span = box[:, 1] - box[:, 0]
            ok = span >= L + stub
            if not ok.any():
                L *= 0.6
                continue
            w = span * ok; i = int(rng.choice(len(clean), p=w / w.sum()))
            T = tot[i]; lo, hi = box[i]
            use_end = rng.random() < p_end and any(anchored[i])
            if use_end:
                # erase from the first/last in-canvas point, keep a stub at the other end
                side = rng.choice([s for s in (0, 1) if anchored[i][s]])
                s0, s1 = (lo, lo + L) if side == 0 else (hi - L, hi)
                if (side == 0 and s1 > T - stub) or (side == 1 and s0 < stub):
                    continue
            else:
                a0, a1 = max(stub, lo), min(T - stub, hi)
                if a1 - a0 < L:
                    continue
                s0 = float(rng.uniform(a0, a1 - L)); s1 = s0 + L
            if any(s0 < b + stub and a - stub < s1 for a, b in gaps[i]):
                continue
            gaps[i].append((s0, s1))
            gp = _slice_poly(clean[i][0], cums[i], s0, s1)
            erased.append({"edge": i, "kind": "gap",
                           "pts": [list(map(float, q)) for q in _densify(gp, 0.01)]})
            break
    # remaining pieces -> noisy edges
    edges, endpts = [], []
    for i, (pl, r) in enumerate(clean):
        T = tot[i]; cuts = sorted(gaps[i]); s = 0.0; keep = []
        for a, b in cuts:
            keep.append((s, a)); s = b
        keep.append((s, T))
        for a, b in keep:
            if b - a < 0.02:
                continue
            fp = _slice_poly(pl, cums[i], a, b)
            if fp is None or len(fp) < 2:
                continue
            d = np.array([rng.normal(0, jitter * 0.5), rng.normal(0, jitter), rng.normal(0, jitter)])
            fp = fp + d
            disp = float(np.linalg.norm(d))
            Lf = float(b - a); zm = float(fp[:, 0].mean())
            if lib is not None:
                c, p_low = lib.sample("true", zm, Lf, rng, d_cond=disp)
            else:
                c, p_low = 1.0, 1.0
            rp = np.clip(r + rng.normal(0, r_bias) + rng.normal(0, r_vstd, len(fp)), 0.008, 0.08)
            edges.append({"id": len(edges), "u": -1, "v": -1, "exists": True,
                          "polyline": [list(map(float, q)) for q in fp],
                          "radius_profile": [float(x) for x in rp],
                          "depth_profile": [float(q[0]) for q in fp],
                          "length": Lf, "confidence": float(c), "p_low": float(p_low)})
            endpts.append(fp[0]); endpts.append(fp[-1])
    nodes = []
    if endpts:
        E = np.asarray(endpts); nid = -np.ones(len(E), int)
        for k in range(len(E)):
            if nid[k] >= 0:
                continue
            grp = np.where((nid < 0) & (np.linalg.norm(E - E[k], axis=1) < 0.02))[0]
            nid[grp] = len(nodes)
            nodes.append({"id": len(nodes), "pos": [float(x) for x in E[grp].mean(0)],
                          "node_kind": "junction" if len(grp) >= 3 else "endpoint"})
        for j, e in enumerate(edges):
            e["u"] = int(nid[2 * j]); e["v"] = int(nid[2 * j + 1])
    return {"noisy": {"nodes": nodes, "edges": edges}, "clean": item["clean"],
            "info": {"erased": erased, "n_gaps": len(erased)}, "mode": "mask",
            "severity": 0.0, "n_arms": len(clean), "map": item.get("map")}
