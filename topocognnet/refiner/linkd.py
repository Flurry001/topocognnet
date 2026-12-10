"""Graph Refiner linking stage (the Linker): endpoint-pairing transformer on Completer output graphs.

Each degree-1 endpoint gets explicit candidate links, a small transformer scores its candidate set
together with a "no link" token, and a global one-to-one matching decodes the links (HEAT /
Relationformer style). Token features are geometry and edge attributes (confidence, p_low, length,
depth, radius only) plus Completer decoder features sampled at NS points along the candidate.

Candidates for endpoint e (tangent from the last 10 cm):
  * other endpoints within 2.0 m, ahead of e, with lateral offset <= 25 cm or angle <= 30 deg
    (endpoints within 10 cm always qualify);
  * T joins: the nearest point q on another edge along the extension, 2 cm to 1.0 m ahead, within
    15 cm of the extension line, crossing angle 60 to 120 deg; q snaps to a node within 5 cm;
  * at most K = 12 per endpoint by geometric score, plus the "no link" token.
Labels come from corrupted / clean graph pairs (see make_labels).
"""
from __future__ import annotations

import math
from collections import Counter
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .bev import IN_CH_LEAN, NL, NZ, VOXL, ZBIN, _densify, rasterize_bev_input

# -- candidate rules (lengths in m, angles in degrees) --
CAND_R = 2.0        # endpoint candidate 3D radius
CAND_LAT = 0.25     # max lateral offset
CAND_ANG = 30.0     # max angle
CAND_BACK = 0.05    # allowed backward projection
CAND_NEAR = 0.10    # endpoints this close skip the cone / ahead rules (broken ends at junctions)
T_R = 1.0           # T join: max distance along the extension
T_MIN = 0.02        # T join: min distance along the extension
T_LAT = 0.15        # T join: lateral tolerance to the extension line
T_ANG = 60.0        # T join: min crossing angle, i.e. 60 to 120 deg
SNAP_NODE = 0.05    # a T point this close to a node snaps to the node
K = 12              # max candidates per endpoint
NS = 8              # samples along each candidate
TAN_LEN = 0.10      # arc length for the end tangent
EXT_LEN = 0.30      # sampling length along the extension for the "no link" token
import os as _os
MAP_L = float(_os.environ.get("TCN_MAP_M", NL * VOXL))   # map side, 4.0 m; TCN_MAP_M overrides (2 m maps)
# -- label rules --
GT_STEP = 0.005     # densify step
GT_TOL = 0.03       # gt_frac tolerance
GT_COVER = 0.5      # coverage fraction to assign an edge to a GT edge
J_TOL = 0.05        # tolerance for an arm end that already reached a GT junction
J_TOL_T = 0.10      # tolerance for edges through J and T points vs GT junctions (noisy edges are displaced)
J_MERGE = 0.02      # GT polyline ends this close form a junction
T_SIDE = 6          # T join angle: max of one-sided tangents over 3 cm / 6 cm windows (target may bend at J)
COLL_COS = -math.cos(math.radians(30))   # collinear arms: tangent angle >= 150 deg
# -- Kalman tube gate (set_gate("kalman"); default is "cone") --
# Each degree-1 endpoint gets a TLS line fit of its edge tail (x0, direction t, residual sigma_res):
#   sigma_pos = max(sigma_res, SIG_POS_MIN), sigma_th = sqrt((sigma_pos / L)^2 + sigma0^2)
#   lateral gate g(s) = k * sqrt(sigma_pos^2 + (s * sigma_th)^2), depth gate likewise with sigma_z.
# Candidates are endpoints (s <= GATE_S_MAX) and T points (s <= GATE_T_MAX) inside the gate, top K by
# Mahalanobis distance. Longer observed tracks give narrower gates, as in multi-target tracking.
GATE = dict(mode="cone", feats=False, sort="mah", fit="adapt", near=0.10)
K_SIG = 3.0          # gate width factor k
SIG0_DEG = 2.0       # min direction sigma0 (deg)
SIG_POS_MIN = 0.015  # min position sigma (m)
SIG_Z_MIN = 0.02     # min depth sigma (m)
FIT_LMAX = 1.5       # max tail fit arc length (m)
FIT_LS = (0.10, 0.20, 0.40, 0.80, FIT_LMAX)   # fit="adapt": take the window with the smallest sigma_th
GATE_S_MAX = 2.5     # max endpoint candidate distance along the extension (m)
GATE_T_MAX = 1.5     # max T join distance along the extension (m)
GATE_NEAR = 0.10     # near-field bypass radius (m): closer endpoints skip the tube / ahead rules.
                     # The tube is only a few cm wide near the end, so right-angle corners need this.
# -- feature dims --
G_BASE = 34
G_EXTRA = 4          # appended with feats=True: [mah_ij, mah_ji, L_i, L_j]
G_DIM = G_BASE
E_DIM = 8
TYPE_NONE, TYPE_END, TYPE_T = 0, 1, 2


def set_gate(mode=None, feats=None, sort=None, fit=None, near=None):
    """Set the process-wide candidate gate and feature switches (None keeps a value); returns the config."""
    global G_DIM, GATE_NEAR
    if mode is not None:
        assert mode in ("cone", "kalman"), mode
        GATE["mode"] = mode
    if feats is not None:
        GATE["feats"] = bool(feats)
    if sort is not None:
        assert sort in ("mah", "score"), sort
        GATE["sort"] = sort
    if fit is not None:
        assert fit in ("adapt", "max"), fit
        GATE["fit"] = fit
    if near is not None:
        GATE_NEAR = float(near)
    GATE["near"] = GATE_NEAR
    G_DIM = G_BASE + (G_EXTRA if GATE["feats"] else 0)
    return dict(GATE)


# ---- graph preprocessing ----
def _attr(e, attr_mode="auto"):
    """(confidence, p_low); with auto, attributes count only if the edge has p_low, else 1.0."""
    if attr_mode == "auto":
        has = "p_low" in e
    else:
        has = attr_mode == "force"
    c = float(e.get("confidence", 1.0)) if has else 1.0
    p = float(e.get("p_low", c)) if has else c
    if not np.isfinite(c):
        c = 1.0
    if not np.isfinite(p):
        p = c
    return min(max(c, 0.0), 1.0), min(max(p, 0.0), 1.0)


def prep_edges(G, attr_mode="auto"):
    """graph json -> list[dict(i, u, v, pl, dense, r, conf, plow, length, raw)]; pl[0] is at u."""
    pos = {n["id"]: np.asarray(n["pos"], float) for n in G.get("nodes", [])}
    out = []
    for e in G.get("edges", []):
        pl = np.asarray(e.get("polyline") or [], float)
        if pl.ndim != 2 or len(pl) < 2 or pl.shape[1] != 3 or e.get("u") == e.get("v"):
            continue
        u, v = e["u"], e["v"]
        if u in pos and v in pos and \
                np.linalg.norm(pl[0] - pos[u]) > np.linalg.norm(pl[-1] - pos[u]):
            u, v = v, u
        L = float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum())
        if L < 1e-6:
            continue
        c, p = _attr(e, attr_mode)
        rp = e.get("radius_profile") or [0.04]
        out.append(dict(i=len(out), u=u, v=v, pl=pl, dense=_densify(pl, GT_STEP),
                        r=float(np.mean(rp)), conf=c, plow=p, length=L, raw=e))
    return out


def _end_tangent(pl, side):
    """Outward tangent at end side (0: pl[0], 1: pl[-1]) -> (unit 3D t3, unit horizontal (y, x) t2, dz/ds)."""
    P = pl if side == 0 else pl[::-1]
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    k = int(np.searchsorted(cum, TAN_LEN))
    if k >= len(P):
        q = P[-1]
    else:
        k = max(k, 1)
        f = (TAN_LEN - cum[k - 1]) / max(cum[k] - cum[k - 1], 1e-9)
        q = P[k - 1] + np.clip(f, 0, 1) * (P[k] - P[k - 1])
    v = P[0] - q
    n3 = np.linalg.norm(v)
    if n3 < 1e-9:
        v = P[0] - P[-1]; n3 = max(np.linalg.norm(v), 1e-9)
    t3 = v / n3
    h = np.linalg.norm(v[1:])
    if h < 1e-6:                                   # near vertical: use the whole polyline's horizontal direction
        w = (P[0] - P[-1])[1:]
        h2 = np.linalg.norm(w)
        t2 = w / h2 if h2 > 1e-6 else np.array([1.0, 0.0])
        slope = 0.0
    else:
        t2 = v[1:] / h
        slope = float(np.clip(v[0] / h, -2.0, 2.0))
    return t3, t2, slope


def _fit_tail(P, L):
    """TLS line fit of the first L of arc length of dense points P (P[0] is the end).

    Returns (x0, outward unit horizontal tk, sigma_res, sigma_z, slope_z, L_eff, exhausted) or None.
    """
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = int(np.searchsorted(cum, L, side="right"))
    Q = P[:max(n, 2)]
    if len(Q) < 2:
        return None
    exhausted = len(Q) >= len(P)
    L_eff = float(cum[len(Q) - 1])
    if L_eff < 1e-4:
        return None
    Y = Q[:, 1:]
    c = Y.mean(0)
    _, sv, vt = np.linalg.svd(Y - c, full_matrices=False)
    tk = vt[0]
    if float((Y[0] - c) @ tk) < 0:
        tk = -tk
    perp = (Y - c) - ((Y - c) @ tk)[:, None] * tk[None]
    sig_res = float(np.sqrt((perp ** 2).sum(1).mean()))
    # depth: linear fit of z against arc length u back from the end; forward z(s) = z0 + slope_z * s
    u = cum[:len(Q)]
    A = np.stack([np.ones_like(u), -u], 1)
    coef, *_ = np.linalg.lstsq(A, Q[:, 0], rcond=None)
    z0, slope_z = float(coef[0]), float(np.clip(coef[1], -2.0, 2.0))
    sig_z = float(np.sqrt(((A @ coef - Q[:, 0]) ** 2).mean()))
    x0 = np.r_[z0, c + float((Y[0] - c) @ tk) * tk]
    return x0, tk, sig_res, sig_z, slope_z, L_eff, exhausted


def track_fit(pl, side):
    """Track fit of an endpoint (Kalman gate state) -> dict(x0, tk, sig_pos, sig_th, sig_z, sig_zth, slope_z, L)."""
    P = _densify(pl if side == 0 else pl[::-1], GT_STEP)
    s0 = math.radians(SIG0_DEG)
    best = None
    Ls = FIT_LS if GATE["fit"] == "adapt" else (FIT_LMAX,)
    for Lw in Ls:
        r = _fit_tail(P, Lw)
        if r is None:
            continue
        x0, tk, sig_res, sig_z, slope_z, L_eff, exhausted = r
        sig_pos = max(sig_res, SIG_POS_MIN)
        sig_th = math.sqrt((sig_pos / L_eff) ** 2 + s0 ** 2)
        sig_zz = max(sig_z, SIG_Z_MIN)
        sig_zth = math.sqrt((sig_zz / L_eff) ** 2 + s0 ** 2)
        cand = dict(x0=x0, tk=tk, sig_pos=sig_pos, sig_th=sig_th, sig_z=sig_zz, sig_zth=sig_zth,
                    slope_z=slope_z, L=L_eff, sig_res=sig_res)
        if best is None or sig_th < best["sig_th"]:
            best = cand
        if exhausted:
            break                                    # edge used up, longer windows add nothing
    if best is None:                                 # degenerate: 10 cm tangent and the widest gate
        p = pl[0] if side == 0 else pl[-1]
        _, t2, slope = _end_tangent(pl, side)
        best = dict(x0=np.asarray(p, float), tk=t2, sig_pos=SIG_POS_MIN,
                    sig_th=math.sqrt((SIG_POS_MIN / 0.01) ** 2 + s0 ** 2), sig_z=SIG_Z_MIN,
                    sig_zth=math.sqrt((SIG_Z_MIN / 0.01) ** 2 + s0 ** 2), slope_z=slope, L=0.01, sig_res=0.0)
    return best


def tube_dist(en, q):
    """Tube gate terms of point q for endpoint en: (s along, lat, dz, sigma_lat(s), sigma_z(s), Mahalanobis)."""
    tf = en["tf"]
    v = q[1:] - tf["x0"][1:]
    s = float(v @ tf["tk"])
    lat = float(np.linalg.norm(v - s * tf["tk"]))
    sp = max(s, 0.0)
    sl = math.sqrt(tf["sig_pos"] ** 2 + (sp * tf["sig_th"]) ** 2)
    sz = math.sqrt(tf["sig_z"] ** 2 + (sp * tf["sig_zth"]) ** 2)
    dz = float(q[0] - (tf["x0"][0] + tf["slope_z"] * s))
    return s, lat, dz, sl, sz, math.sqrt((lat / sl) ** 2 + (dz / sz) ** 2)


def endpoints(edges):
    """Degree-1 endpoints (each with its track fit tf) and node degrees."""
    deg = Counter()
    for e in edges:
        deg[e["u"]] += 1; deg[e["v"]] += 1
    ends = []
    for e in edges:
        for side, nid in ((0, e["u"]), (1, e["v"])):
            if deg[nid] != 1:
                continue
            p = e["pl"][0] if side == 0 else e["pl"][-1]
            t3, t2, slope = _end_tangent(e["pl"], side)
            ends.append(dict(k=len(ends), edge=e["i"], side=side, node=nid, p=p,
                             t3=t3, t2=t2, slope=slope, tf=track_fit(e["pl"], side)))
    return ends, deg


# ---- candidate generation ----
class _Evidence:
    """KD tree over the 5 mm dense points of all edges, with edge labels."""

    def __init__(self, edges):
        if edges:
            self.pts = np.concatenate([e["dense"] for e in edges])
            self.lab = np.concatenate([np.full(len(e["dense"]), e["i"]) for e in edges])
        else:
            self.pts = np.zeros((0, 3)); self.lab = np.zeros(0, int)
        self.tree = cKDTree(self.pts) if len(self.pts) else None
        self.off = {}
        o = 0
        for e in edges:
            self.off[e["i"]] = o; o += len(e["dense"])


def gen_candidates(edges, ends, deg, ev=None):
    """Candidate list per endpoint, sorted and truncated to K."""
    ev = ev or _Evidence(edges)
    EP = np.array([en["p"] for en in ends]).reshape(-1, 3)
    tree_end = cKDTree(EP) if len(EP) else None
    cands = [[] for _ in ends]
    kal = GATE["mode"] == "kalman"
    for i, en in enumerate(ends):
        p, t2, t3 = en["p"], en["t2"], en["t3"]
        tf = en["tf"]
        cl = []
        # endpoint candidates
        r_q = GATE_S_MAX if kal else CAND_R
        r_near = GATE_NEAR if kal else CAND_NEAR
        for j in (tree_end.query_ball_point(p, r_q) if tree_end is not None else []):
            if j == i or ends[j]["edge"] == en["edge"]:
                continue
            v = EP[j] - p; v2 = v[1:]
            along = float(v2 @ t2); lat = float(np.linalg.norm(v2 - along * t2))
            ang = math.degrees(math.atan2(lat, along))
            d = float(np.linalg.norm(v))
            s_k, lat_k, dz_k, sl_k, sz_k, mah = tube_dist(en, EP[j])
            if kal:
                if d > r_near and (s_k < -CAND_BACK or s_k > GATE_S_MAX
                                   or lat_k > K_SIG * sl_k or abs(dz_k) > K_SIG * sz_k):
                    continue
            elif d > r_near and (along < -CAND_BACK or not (lat <= CAND_LAT or ang <= CAND_ANG)):
                continue
            tj = ends[j]["t2"]
            face = math.degrees(math.acos(float(np.clip(-(t2 @ tj), -1, 1))))
            mah_j = tube_dist(ends[j], p)[5]
            cl.append(dict(type=TYPE_END, j=j, q=EP[j], d=d, along=along, lat=lat, ang=ang,
                           face=face, score=d / CAND_R + lat / CAND_LAT + ang / CAND_ANG + face / 90.0,
                           mah=mah, mah_j=mah_j, s_k=s_k, lat_k=lat_k, dz_k=dz_k))
        # T join candidates: coarse edge search with balls along the extension, then exact per edge
        if ev.tree is not None:
            if kal:
                t_max = GATE_T_MAX
                rad = max(0.25, K_SIG * math.sqrt(tf["sig_pos"] ** 2 + (t_max * tf["sig_th"]) ** 2))
                ray = tf["x0"][None] + np.linspace(0.0, t_max, 11)[:, None] * np.r_[0.0, tf["tk"]][None]
            else:
                t_max, rad = T_R, 0.25
                ray = p[None] + np.linspace(0.0, t_max, 11)[:, None] * np.r_[0.0, t2][None]
            near = set()
            for hits in ev.tree.query_ball_point(ray, rad):
                near.update(ev.lab[hits].tolist())
            near.discard(en["edge"])
            for b in sorted(near):
                eb = edges[b]
                D = eb["dense"]
                V = D[:, 1:] - p[1:]
                al = V @ t2
                lt = np.linalg.norm(V - al[:, None] * t2[None], axis=1)
                if kal:
                    Vk = D[:, 1:] - tf["x0"][1:]
                    sk = Vk @ tf["tk"]
                    lk = np.linalg.norm(Vk - sk[:, None] * tf["tk"][None], axis=1)
                    spk = np.maximum(sk, 0.0)
                    slk = np.sqrt(tf["sig_pos"] ** 2 + (spk * tf["sig_th"]) ** 2)
                    szk = np.sqrt(tf["sig_z"] ** 2 + (spk * tf["sig_zth"]) ** 2)
                    dzk = D[:, 0] - (tf["x0"][0] + tf["slope_z"] * sk)
                    mahk = np.sqrt((lk / slk) ** 2 + (dzk / szk) ** 2)
                    ok = (sk >= T_MIN) & (sk <= t_max) & (lk <= K_SIG * slk) & (np.abs(dzk) <= K_SIG * szk)
                    if not ok.any():
                        continue
                    idx = np.where(ok)[0]
                    k = int(idx[np.argmin(mahk[idx] + 0.5 * sk[idx])])
                else:
                    ok = (al >= T_MIN) & (al <= T_R) & (lt <= T_LAT)
                    if not ok.any():
                        continue
                    idx = np.where(ok)[0]
                    k = int(idx[np.argmin(lt[idx] + 0.02 * al[idx])])   # closest to the extension, nearer first
                q = D[k]
                # crossing angle: largest over one-sided tangents on either side of q, so a target edge
                # that bends at the junction is still accepted
                theta, tb2 = -1.0, None
                for w in (T_SIDE, 2 * T_SIDE):            # 3 cm and 6 cm windows
                    k0, k1 = max(k - w, 0), min(k + w, len(D) - 1)
                    for tv in (D[k] - D[k0], D[k1] - D[k]):
                        h = float(np.linalg.norm(tv[1:]))
                        if h < 1e-9:
                            continue
                        cand_t = tv[1:] / h
                        th = math.degrees(math.acos(float(np.clip(abs(t2 @ cand_t), 0, 1))))
                        if th > theta:
                            theta, tb2 = th, cand_t
                if tb2 is None or theta < T_ANG:
                    continue
                d_u, d_v = np.linalg.norm(q - eb["pl"][0]), np.linalg.norm(q - eb["pl"][-1])
                end_dist = float(min(d_u, d_v))
                snap = -1
                if end_dist < SNAP_NODE:
                    nid = eb["u"] if d_u <= d_v else eb["v"]
                    if deg[nid] == 1:
                        continue                     # handled as an endpoint candidate
                    snap = nid
                    q = eb["pl"][0] if d_u <= d_v else eb["pl"][-1]
                d = float(np.linalg.norm(q - p))
                ang = math.degrees(math.atan2(float(lt[k]), float(al[k])))
                s_k, lat_k, dz_k, _, _, mah = tube_dist(en, q)
                cl.append(dict(type=TYPE_T, edge=b, q=q, kdense=k, snap=snap, d=d,
                               along=float(al[k]), lat=float(lt[k]), ang=ang, face=theta,
                               tb2=tb2, end_dist=end_dist,
                               score=d / CAND_R + lt[k] / CAND_LAT + ang / CAND_ANG
                               + (90.0 - theta) / 30.0,
                               mah=mah, mah_j=0.0, s_k=s_k, lat_k=lat_k, dz_k=dz_k))
        if kal and GATE["sort"] == "mah":
            # Mahalanobis first, then distance; T joins also pay for crossing angle off 90 deg
            cl.sort(key=lambda c: c["mah"] + 0.5 * max(c["s_k"], 0.0) / GATE_S_MAX
                    + (0.0 if c["type"] == TYPE_END else (90.0 - c["face"]) / 90.0))
        else:
            cl.sort(key=lambda c: c["score"])
        cands[i] = cl[:K]
    # reciprocity flag and rank in the other endpoint's list
    pos_in = {}
    for i, cl in enumerate(cands):
        for r, c in enumerate(cl):
            if c["type"] == TYPE_END:
                pos_in[(i, c["j"])] = r
    for i, cl in enumerate(cands):
        for r, c in enumerate(cl):
            c["rank"] = r
            if c["type"] == TYPE_END:
                rr = pos_in.get((c["j"], i))
                c["recip"] = rr is not None
                c["rank_in_j"] = rr if rr is not None else K
            else:
                c["recip"] = False; c["rank_in_j"] = K
    return cands, ev


# ---- features ----
def _gap_frac(ev, p, q, own):
    """Over 8 samples at t in [0.1, 0.9] of the gap: fraction near any edge, fraction near a third edge."""
    if ev.tree is None:
        return 0.0, 0.0
    s = p[None] + np.linspace(0.1, 0.9, 8)[:, None] * (q - p)[None]
    hits = ev.tree.query_ball_point(s, 0.06)
    any_h = np.array([len(h) > 0 for h in hits], float)
    third = np.array([any(int(l) not in own for l in ev.lab[h]) for h in hits], float)
    return float(any_h.mean()), float(third.mean())


def endpoint_context(en, edges, n_cand):
    e = edges[en["edge"]]
    p = en["p"]
    border = min(p[1], p[2], MAP_L - p[1], MAP_L - p[2])
    return np.array([e["conf"], e["plow"], min(e["length"], 4.0) / 4.0, p[0] * 2.0,
                     e["r"] * 20.0, en["slope"], n_cand / K, min(max(border, 0.0), 0.5) / 0.5],
                    np.float32)


def cand_features(en, c, ends, edges, ev, n_cand):
    """Geometry and attribute features of one candidate, shape (G_DIM,)."""
    ei = edges[en["edge"]]
    p, t2, slope_i = en["p"], en["t2"], en["slope"]
    q = c["q"]
    v = q - p
    dz = float(v[0])
    d2 = float(np.linalg.norm(v[1:]))
    if c["type"] == TYPE_END:
        enj = ends[c["j"]]; ej = edges[enj["edge"]]
        w = p[1:] - q[1:]; along_j = float(w @ enj["t2"])
        lat_j = float(np.linalg.norm(w - along_j * enj["t2"]))
        cos_face = float(-(t2 @ enj["t2"]))
        slope_j = enj["slope"]
        dz_pred = 0.5 * (abs(q[0] - (p[0] + slope_i * c["along"]))
                         + abs(p[0] - (q[0] + slope_j * along_j)))
        own = {ei["i"], ej["i"]}
        end_dist = 0.0; deg_t = 1.0
        conf_j, plow_j, len_j, r_j = ej["conf"], ej["plow"], ej["length"], ej["r"]
    else:
        ej = edges[c["edge"]]
        w = p[1:] - q[1:]; along_b = float(w @ c["tb2"])
        lat_j = float(np.linalg.norm(w - along_b * c["tb2"]))
        cos_face = float(abs(t2 @ c["tb2"]))
        slope_j = 0.0
        dz_pred = abs(q[0] - (p[0] + slope_i * c["along"]))
        own = {ei["i"], ej["i"]}
        end_dist = min(c["end_dist"], 1.0)
        deg_t = 2.0 if c["snap"] < 0 else float(min(_deg_cache.get(c["snap"], 2), 6))
        conf_j, plow_j, len_j, r_j = ej["conf"], ej["plow"], ej["length"], ej["r"]
    evid, third = _gap_frac(ev, p, q, own)
    lat_i = c["lat"]
    lat_anchor = lat_i if ei["conf"] >= conf_j else lat_j
    f = np.array([
        1.0 if c["type"] == TYPE_END else 0.0,        # 0 endpoint candidate
        1.0 if c["type"] == TYPE_T else 0.0,          # 1 T join
        c["d"],                                       # 2 3D distance
        d2,                                           # 3 horizontal distance
        c["along"],                                   # 4 projection on the extension
        lat_i,                                        # 5 target offset from e's extension
        lat_j,                                        # 6 e's offset from the target-side tangent
        c["ang"] / 90.0,                              # 7 direction angle
        c["face"] / 90.0,                             # 8 facing angle (endpoint) / crossing angle (T)
        cos_face,                                     # 9
        dz * 5.0,                                     # 10 signed dz
        abs(dz) * 5.0,                                # 11 |dz|
        dz_pred * 5.0,                                # 12 depth extrapolation error
        abs(ei["r"] - r_j) * 20.0,                    # 13 radius difference
        ei["conf"], conf_j, ei["plow"], plow_j,       # 14-17 confidence / p_low of both sides
        min(ei["length"], 4.0) / 4.0,                 # 18 edge lengths of both sides
        min(len_j, 4.0) / 4.0,                        # 19
        third,                                        # 20 gap fraction crossed by a third edge
        evid,                                         # 21 gap fraction with any edge evidence
        lat_anchor,                                   # 22 offset of the low-confidence end from the other's extension
        abs(ei["conf"] - conf_j),                     # 23 confidence asymmetry
        end_dist,                                     # 24 T point distance to the target edge end
        deg_t / 4.0,                                  # 25 node degree at the target
        1.0 if c["recip"] else 0.0,                   # 26 reciprocal candidate
        c["rank"] / K,                                # 27 geometric rank
        c["rank_in_j"] / K,                           # 28 rank in the other endpoint's list
        n_cand / K,                                   # 29 candidate count
        ei["r"] * 20.0, r_j * 20.0,                   # 30-31 radii of both sides
        slope_i, slope_j,                             # 32-33 depth slopes of both sides
    ], np.float32)
    if GATE["feats"]:
        L_j = ends[c["j"]]["tf"]["L"] if c["type"] == TYPE_END else 0.0
        f = np.concatenate([f, np.array([
            min(c["mah"], 3 * K_SIG) / K_SIG,         # 34 Mahalanobis distance of the target in this end's gate
            min(c["mah_j"], 3 * K_SIG) / K_SIG,       # 35 the reverse (0 for T joins)
            en["tf"]["L"] / FIT_LMAX,                 # 36 track fit length of this end
            L_j / FIT_LMAX,                           # 37 track fit length of the target end
        ], np.float32)])
    assert len(f) == G_DIM
    return f


_deg_cache: dict = {}


def sample_points(en, c):
    """NS evenly spaced points along the candidate (EXT_LEN ahead for "no link"), world (z, y, x)."""
    p = en["p"]
    if c is None:
        q = p + en["t3"] * EXT_LEN
    else:
        q = c["q"]
    s = np.linspace(0.0, 1.0, NS)[:, None]
    pts = p[None] + s * (q - p)[None]
    pts[:, 0] = np.clip(pts[:, 0], 0.0, NZ * ZBIN - 1e-4)
    pts[:, 1:] = np.clip(pts[:, 1:], 0.0, MAP_L - 1e-4)
    return pts.astype(np.float32)


def build_item_tensors(G, attr_mode="auto"):
    """graph -> endpoints, candidates, features and sample points (numpy; no BEV, no labels)."""
    edges = prep_edges(G, attr_mode)
    ends, deg = endpoints(edges)
    _deg_cache.clear(); _deg_cache.update(deg)
    cands, ev = gen_candidates(edges, ends, deg)
    n = len(ends)
    geo = np.zeros((n, K + 1, G_DIM), np.float32)
    ctx = np.zeros((n, E_DIM), np.float32)
    pts = np.zeros((n, K + 1, NS, 3), np.float32)
    mask = np.zeros((n, K + 1), bool)
    types = np.zeros((n, K + 1), np.int64)
    for i, en in enumerate(ends):
        cl = cands[i]
        ctx[i] = endpoint_context(en, edges, len(cl))
        mask[i, 0] = True; types[i, 0] = TYPE_NONE
        pts[i, 0] = sample_points(en, None)
        for r, c in enumerate(cl):
            geo[i, r + 1] = cand_features(en, c, ends, edges, ev, len(cl))
            pts[i, r + 1] = sample_points(en, c)
            mask[i, r + 1] = True; types[i, r + 1] = c["type"]
    return dict(edges=edges, ends=ends, deg=deg, cands=cands, ev=ev,
                geo=geo, ctx=ctx, pts=pts, mask=mask, types=types)


# ---- labels from corrupted / clean pairs ----
def _proj_arc(pt, pl, cum):
    a, b = pl[:-1], pl[1:]; ab = b - a
    L2 = (ab * ab).sum(1) + 1e-12
    t = np.clip(((pt - a) * ab).sum(1) / L2, 0, 1)
    q = a + t[:, None] * ab
    d = np.linalg.norm(pt - q, axis=1); k = int(np.argmin(d))
    return float(d[k]), float(cum[k] + t[k] * np.sqrt(L2[k]))


def gt_assign(edges, clean):
    """Assign each noisy edge to the GT edge covering most of its dense points (at least GT_COVER).

    Returns assign[i] (-1 if none), arcs[i] = (GT arc length at pl[0], at pl[-1]), cpls, cums.
    """
    cpls = [np.asarray(pl, float) for pl, _ in clean if len(pl) >= 2]
    cums = [np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))])
            for pl in cpls]
    assign = -np.ones(len(edges), int); arcs = np.zeros((len(edges), 2))
    if not cpls or not edges:
        return assign, arcs, cpls, cums
    gd = [_densify(pl, GT_STEP) for pl in cpls]
    glab = np.concatenate([np.full(len(d), g) for g, d in enumerate(gd)])
    tree = cKDTree(np.concatenate(gd))
    for e in edges:
        hits = tree.query_ball_point(e["dense"], GT_TOL)
        cnt = Counter()
        for h in hits:
            for g in set(glab[h].tolist()):
                cnt[g] += 1
        if not cnt:
            continue
        g, n = cnt.most_common(1)[0]
        if n / len(e["dense"]) < GT_COVER:
            continue
        assign[e["i"]] = g
        arcs[e["i"]] = (_proj_arc(e["pl"][0], cpls[g], cums[g])[1],
                        _proj_arc(e["pl"][-1], cpls[g], cums[g])[1])
    return assign, arcs, cpls, cums


def gt_junctions(cpls):
    """GT junctions where at least 3 polyline ends meet -> [(pos, [(g, which)])]."""
    ends = []
    for g, pl in enumerate(cpls):
        ends.append((g, 0, pl[0])); ends.append((g, 1, pl[-1]))
    used = [False] * len(ends); J = []
    for i in range(len(ends)):
        if used[i]:
            continue
        grp = [j for j in range(len(ends)) if np.linalg.norm(ends[j][2] - ends[i][2]) < J_MERGE]
        for j in grp:
            used[j] = True
        if len(grp) >= 3:
            J.append((np.mean([ends[j][2] for j in grp], 0), [(ends[j][0], ends[j][1]) for j in grp]))
    return J


def make_labels(it, clean):
    """Labels for build_item_tensors output -> y (n, K+1) bool, gaps, assign, lab (for link_correct).

    Positives: cont (facing ends of consecutive fragments of one GT edge), coll (collinear arms
    through a GT junction J), jat (arm ends already at J), J (T join onto an edge through J, else an
    arm end at J), corner (two arms with nothing else to join). Arms with no target are deferred to a
    second pass. Each end gets only its highest-priority class, so a crossing is not read as two corners.
    """
    edges, ends, cands, ev = it["edges"], it["ends"], it["cands"], it["ev"]
    assign, arcs, cpls, cums = gt_assign(edges, clean)
    end_of = {(en["edge"], en["side"]): en["k"] for en in ends}
    pos_pairs = set(); t_pos = {}; gaps = []
    by_g = {}
    for i in range(len(edges)):
        if assign[i] >= 0:
            by_g.setdefault(int(assign[i]), []).append(i)
    for g, frs in by_g.items():
        frs = sorted(frs, key=lambda i: arcs[i].mean())
        for a, b in zip(frs[:-1], frs[1:]):
            sa_hi, sb_lo = arcs[a].max(), arcs[b].min()
            if sb_lo < sa_hi - 0.02:
                continue                                   # overlapping arcs (duplicates) are not a gap
            ka = end_of.get((a, int(arcs[a][1] >= arcs[a][0])))
            kb = end_of.get((b, int(arcs[b][1] < arcs[b][0])))
            if ka is None or kb is None:
                continue
            pos_pairs.add((ka, kb)); pos_pairs.add((kb, ka))
            gaps.append(dict(kind="cont", a=ka, b=kb, L=float(sb_lo - sa_hi)))
    for Jp, members in gt_junctions(cpls):
        inc_g = {g for g, _ in members}
        arms = []
        for g, which in members:
            frs = by_g.get(g, [])
            if not frs:
                continue
            tgt = 0.0 if which == 0 else cums[g][-1]
            f = min(frs, key=lambda i: np.abs(arcs[i] - tgt).min())
            side = int(abs(arcs[f][1] - tgt) < abs(arcs[f][0] - tgt))
            k = end_of.get((f, side))
            if k is None or abs(arcs[f][side] - tgt) > CAND_R:
                continue
            pl = cpls[g]
            tg = (pl[1] - pl[0]) if which == 0 else (pl[-2] - pl[-1])
            tg2 = tg[1:] / max(np.linalg.norm(tg[1:]), 1e-9)
            p = ends[k]["p"]
            arms.append(dict(k=k, tg2=tg2, g=g, dist=float(np.linalg.norm(p - Jp)),
                             along=float((Jp - p)[1:] @ ends[k]["t2"])))
        if not arms:
            continue
        # free ends already at J (on fragments of an incident GT edge)
        at_ends = [en["k"] for en in ends
                   if assign[en["edge"]] in inc_g and np.linalg.norm(en["p"] - Jp) <= J_TOL]
        # edges through J: on an incident GT edge, passing within J_TOL_T, both ends farther than J_TOL_T
        thru = set()
        if ev.tree is not None:
            for l in ev.lab[ev.tree.query_ball_point(Jp, J_TOL_T)]:
                b = int(l); eb = edges[b]
                if assign[b] in inc_g and min(np.linalg.norm(eb["pl"][0] - Jp),
                                              np.linalg.norm(eb["pl"][-1] - Jp)) > J_TOL_T:
                    thru.add(b)
        # pair up arm ends already at J (small gaps)
        at_arm = sorted({a["k"] for a in arms if a["dist"] <= J_TOL})
        jat_pairs = [(k1, k2) for k1, k2 in combinations(at_arm, 2)
                     if ends[k1]["edge"] != ends[k2]["edge"]]
        for k1, k2 in jat_pairs:
            pos_pairs.add((k1, k2)); pos_pairs.add((k2, k1))
        if jat_pairs:
            gaps.append(dict(kind="jat", pairs=jat_pairs, J=Jp))
        # arms short of J, one class by priority: (1) collinear pair across J, (2) T join onto an edge
        # through J, (3) an arm end at J, (4) corner between two unsupported arms; else deferred
        far = {a["k"]: a for a in arms if a["dist"] > J_TOL and a["along"] > 0}
        coll = {k: set() for k in far}
        for a1, a2 in combinations(far.values(), 2):
            if float(a1["tg2"] @ a2["tg2"]) <= COLL_COS:
                coll[a1["k"]].add(a2["k"]); coll[a2["k"]].add(a1["k"])
                pos_pairs.add((a1["k"], a2["k"])); pos_pairs.add((a2["k"], a1["k"]))
                gaps.append(dict(kind="coll", a=a1["k"], b=a2["k"], J=Jp))
        orphan = []
        for k, a in far.items():
            if coll[k]:
                continue
            thru_k = thru - {ends[k]["edge"]}
            tg_ends = [k2 for k2 in at_ends if k2 != k and ends[k2]["edge"] != ends[k]["edge"]]
            if thru_k:
                t_pos.setdefault(k, []).append((Jp, thru_k))
                gaps.append(dict(kind="J", a=k, J=Jp, ends=[], thru=sorted(thru_k), dist=a["dist"]))
            elif tg_ends:
                for k2 in tg_ends:
                    pos_pairs.add((k, k2)); pos_pairs.add((k2, k))
                gaps.append(dict(kind="J", a=k, J=Jp, ends=tg_ends, thru=[], dist=a["dist"]))
            else:
                orphan.append(k)
        paired = set()
        for k1, k2 in combinations(orphan, 2):
            if ends[k1]["edge"] != ends[k2]["edge"]:
                pos_pairs.add((k1, k2)); pos_pairs.add((k2, k1))
                gaps.append(dict(kind="corner", a=k1, b=k2, J=Jp))
                paired.update((k1, k2))
        for k in orphan:
            if k not in paired:
                gaps.append(dict(kind="J", a=k, J=Jp, ends=[], thru=[], dist=far[k]["dist"]))
    n = len(ends)
    y = np.zeros((n, K + 1), bool)
    for i in range(n):
        for r, c in enumerate(cands[i]):
            if c["type"] == TYPE_END:
                y[i, r + 1] = (i, c["j"]) in pos_pairs
            else:
                y[i, r + 1] = any(c["edge"] in th and np.linalg.norm(c["q"] - Jp) <= J_TOL_T
                                  for Jp, th in t_pos.get(i, []))
        y[i, 0] = not y[i, 1:].any()
    return y, gaps, assign, dict(pos_pairs=pos_pairs, t_pos=t_pos)


def gap_deferred(gap):
    """True for a gap one pass cannot close (an arm with no end at J, no edge through J, no collinear arm)."""
    return gap["kind"] == "J" and not gap["ends"] and not gap["thru"]


def _has_pair(cands, a, b):
    return any(c["type"] == TYPE_END and c["j"] == b for c in cands[a]) or \
        any(c["type"] == TYPE_END and c["j"] == a for c in cands[b])


def gap_covered(gap, cands):
    """True if the candidate set covers the GT gap (recall upper bound)."""
    kind = gap["kind"]
    if kind in ("cont", "coll", "corner"):
        return _has_pair(cands, gap["a"], gap["b"])
    if kind == "jat":
        return any(_has_pair(cands, a, b) for a, b in gap["pairs"])
    k, J = gap["a"], gap["J"]
    if any(_has_pair(cands, k, k2) for k2 in gap["ends"]):
        return True
    return any(c["type"] == TYPE_T and c["edge"] in gap["thru"]
               and np.linalg.norm(c["q"] - J) <= J_TOL_T for c in cands[k])


def gap_closed(gap, links):
    """True if the decoded links close the GT gap; links: list[dict(type, i, j | edge, q)]."""
    kind = gap["kind"]
    pairs = {frozenset((l["i"], l["j"])) for l in links if l["type"] == TYPE_END}
    if kind in ("cont", "coll", "corner"):
        return frozenset((gap["a"], gap["b"])) in pairs
    if kind == "jat":
        return any(frozenset(pq) in pairs for pq in gap["pairs"])
    k, J = gap["a"], gap["J"]
    if any(frozenset((k, k2)) in pairs for k2 in gap["ends"]):
        return True
    return any(l["type"] == TYPE_T and l["i"] == k and l["edge"] in gap["thru"]
               and np.linalg.norm(l["q"] - J) <= J_TOL_T for l in links)


def link_correct(l, lab):
    """True if a decoded link is a positive (endpoint pair, or T join on an edge through a GT junction)."""
    if l["type"] == TYPE_END:
        return (l["i"], l["j"]) in lab["pos_pairs"]
    return any(l["edge"] in th and np.linalg.norm(l["q"] - Jp) <= J_TOL_T
               for Jp, th in lab["t_pos"].get(l["i"], []))


def transform_graph(G, clean, flip_y=False, flip_x=False, transpose=False):
    """Augmentation: flip / transpose the graph and clean polylines (z, y, x) within [0, MAP_L]^2."""
    if not (flip_y or flip_x or transpose):
        return G, clean

    def _t(P):
        P = np.array(P, float, copy=True)
        if P.ndim == 1:
            P = P[None]; one = True
        else:
            one = False
        if flip_y:
            P[:, 1] = MAP_L - P[:, 1]
        if flip_x:
            P[:, 2] = MAP_L - P[:, 2]
        if transpose:
            P[:, [1, 2]] = P[:, [2, 1]]
        return P[0] if one else P

    G2 = dict(G)
    G2["nodes"] = [dict(n, pos=_t(n["pos"]).tolist()) for n in G.get("nodes", [])]
    G2["edges"] = [dict(e, polyline=_t(e["polyline"]).tolist()) if e.get("polyline") else dict(e)
                   for e in G.get("edges", [])]
    clean2 = [(_t(pl), r) for pl, r in clean]
    return G2, clean2


# ---- BEV features from the frozen Completer ----
class BevFeat:
    """Frozen Completer (BEV BasicUNet, in_ch read from the state_dict); hooks the upcat_1 output.

    sample() bilinearly samples decoder features plus [cl@z, cl_max, junc, del] probabilities at world points.
    """

    def __init__(self, ckpt, device="cpu"):
        from monai.networks.nets import BasicUNet
        sd = torch.load(ckpt, map_location="cpu")
        if "model" in sd and "conv_0.conv_0.conv.weight" not in sd:
            sd = sd["model"]
        self.in_ch = int(sd["conv_0.conv_0.conv.weight"].shape[1])
        self.out_ch = int(sd["final_conv.weight"].shape[0])
        feats = (int(sd["conv_0.conv_0.conv.weight"].shape[0]),
                 int(sd["down_1.convs.conv_0.conv.weight"].shape[0]),
                 int(sd["down_2.convs.conv_0.conv.weight"].shape[0]),
                 int(sd["down_3.convs.conv_0.conv.weight"].shape[0]),
                 int(sd["down_4.convs.conv_0.conv.weight"].shape[0]),
                 int(sd["final_conv.weight"].shape[1]))
        self.c_dec = feats[5]
        self.f_dim = self.c_dec + 4
        self.m = BasicUNet(spatial_dims=2, in_channels=self.in_ch, out_channels=self.out_ch,
                           features=feats)
        self.m.load_state_dict(sd)
        self.m.eval().to(device)
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.device = device
        self.topo = False        # set by the caller for the topology input layout (same channel count)
        self._f = None
        self.m.upcat_1.register_forward_hook(lambda mod, inp, out: setattr(self, "_f", out))
        self._warned = False

    def adapt(self, x: np.ndarray) -> np.ndarray:
        """Zero-pad or truncate raster channels to the checkpoint's in_ch."""
        if x.shape[0] == self.in_ch:
            return x
        if not self._warned:
            print(f"[BevFeat] raster has {x.shape[0]} ch, ckpt expects {self.in_ch}: "
                  f"{'zero-padding' if x.shape[0] < self.in_ch else 'truncating'}", flush=True)
            self._warned = True
        if x.shape[0] < self.in_ch:
            pad = np.zeros((self.in_ch - x.shape[0],) + x.shape[1:], x.dtype)
            return np.concatenate([x, pad], 0)
        return x[:self.in_ch]

    @torch.no_grad()
    def run(self, x):
        """x: (in_ch, NL, NL) -> (F (1, C, NL, NL), sigmoid P (1, out_ch, NL, NL))."""
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(self.adapt(x))
        x = x.to(self.device, torch.float32)[None]
        use_amp = self.device != "cpu"
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logit = self.m(x)
        return self._f.float(), torch.sigmoid(logit.float())

    @torch.no_grad()
    def run_batch(self, xs):
        """xs: list of (in_ch, NL, NL) -> (F (b, C, NL, NL), sigmoid P (b, out_ch, NL, NL))."""
        x = torch.stack([torch.from_numpy(self.adapt(np.ascontiguousarray(v))) for v in xs])
        x = x.to(self.device, torch.float32)
        use_amp = self.device != "cpu"
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logit = self.m(x)
        return self._f.float(), torch.sigmoid(logit.float())

    @torch.no_grad()
    def sample(self, Fm, P, pts):
        """pts (N, S, 3) world (z, y, x) -> (N, S, f_dim)."""
        if pts.numel() == 0:
            return torch.zeros((pts.shape[0], pts.shape[1], self.f_dim), device=self.device)
        pts = pts.to(self.device, torch.float32)
        gx = (pts[..., 2] / VOXL) / NL * 2 - 1
        gy = (pts[..., 1] / VOXL) / NL * 2 - 1
        grid = torch.stack([gx, gy], -1)[None]                       # (1,N,S,2)
        f = F.grid_sample(Fm, grid, mode="bilinear", align_corners=False)[0]      # (C,N,S)
        pr = F.grid_sample(P, grid, mode="bilinear", align_corners=False)[0]      # (out,N,S)
        cl = pr[:NZ]                                                 # (NZ,N,S)
        zb = (pts[..., 0] / ZBIN).long().clamp(0, NZ - 1)            # (N,S)
        zi = torch.stack([(zb - 1).clamp(0, NZ - 1), zb, (zb + 1).clamp(0, NZ - 1)], 0)  # (3,N,S)
        cl_z = torch.gather(cl, 0, zi).max(0).values                 # (N,S)
        cl_max = cl.max(0).values
        junc = pr[NZ]
        dl = pr[NZ + 1] if P.shape[1] > NZ + 1 else torch.zeros_like(junc)
        out = torch.cat([f, cl_z[None], cl_max[None], junc[None], dl[None]], 0)   # (f_dim,N,S)
        return out.permute(1, 2, 0).contiguous()


# ---- model ----
class LinkD(nn.Module):
    """The Linker: a small TransformerEncoder over each endpoint's candidate tokens, one logit per token.

    token = MLP(geometry) + MLP(endpoint context) + MLP(NS x f_dim BEV samples, in order) + type embedding.
    """

    def __init__(self, f_dim, g_dim=None, e_dim=E_DIM, ns=NS, d=128, layers=2, heads=4, dropout=0.1):
        super().__init__()
        g_dim = G_DIM if g_dim is None else g_dim          # read at call time, set_gate may change G_DIM
        self.cfg = dict(f_dim=f_dim, g_dim=g_dim, e_dim=e_dim, ns=ns, d=d, layers=layers, heads=heads)
        self.geo = nn.Sequential(nn.Linear(g_dim, d), nn.GELU(), nn.Linear(d, d))
        self.ctx = nn.Sequential(nn.Linear(e_dim, d), nn.GELU(), nn.Linear(d, d))
        self.bev_norm = nn.LayerNorm(f_dim)
        self.bev = nn.Sequential(nn.Linear(ns * f_dim, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Embedding(3, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=dropout, batch_first=True,
                                         activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def forward(self, geo, ctx, bevf, types, mask):
        """geo (B,T,G) ctx (B,E) bevf (B,T,NS,f) types (B,T) mask (B,T) -> logits (B,T), -1e4 where masked."""
        B, T = mask.shape
        b = self.bev_norm(bevf).flatten(2)
        h = self.geo(geo) + self.ctx(ctx)[:, None] + self.bev(b) + self.type_emb(types)
        h = self.enc(h, src_key_padding_mask=~mask)
        logits = self.out(h).squeeze(-1)
        return logits.masked_fill(~mask, -1e4)


def linkd_loss(logits, y, mask, pos_w=1.0):
    """Per-endpoint CE over candidates, -log of the summed softmax over positives; y (B, T) bool."""
    lse_all = torch.logsumexp(logits, -1)
    lp = logits.masked_fill(~(y & mask), -1e4)
    lse_pos = torch.logsumexp(lp, -1)
    l = lse_all - lse_pos
    w = torch.where(y[:, 1:].any(-1), torch.full_like(l, pos_w), torch.ones_like(l))
    return (l * w).sum() / w.sum().clamp_min(1.0)


# ---- decoding (global one-to-one matching) ----
def decode_links(it, probs, thr=0.5, method="greedy"):
    """probs (n, K+1) softmax -> links list[dict(type, i, j | edge, q, kdense, snap, score)].

    An endpoint pair scores the mean of both directions; each endpoint gets at most one link, while a
    T target edge may receive several.
    """
    ends, cands = it["ends"], it["cands"]
    n = len(ends)
    pair = {}
    tl = []
    for i in range(n):
        for r, c in enumerate(cands[i]):
            p = float(probs[i, r + 1])
            if c["type"] == TYPE_END:
                key = (min(i, c["j"]), max(i, c["j"]))
                pair.setdefault(key, []).append(p)
            else:
                tl.append((p, i, c))
    items = [(float(np.mean(v)), a, b, None) for (a, b), v in pair.items()]
    items += [(p, i, None, c) for p, i, c in tl]
    items = [x for x in items if x[0] >= thr]
    links = []
    if method == "blossom":
        try:
            import networkx as nx
            Gm = nx.Graph()
            for s, a, b, c in items:
                if c is None:
                    Gm.add_edge(("e", a), ("e", b), weight=s, data=(a, b, None))
                else:
                    Gm.add_edge(("e", a), ("t", a, c["rank"]), weight=s, data=(a, None, c))
            M = nx.max_weight_matching(Gm, maxcardinality=False)
            for u, v in M:
                a, b, c = Gm[u][v]["data"]
                s = Gm[u][v]["weight"]
                links.append(dict(type=TYPE_END, i=a, j=b, score=s) if c is None else
                             dict(type=TYPE_T, i=a, edge=c["edge"], q=c["q"], kdense=c["kdense"],
                                  snap=c["snap"], score=s))
            return links
        except ImportError:
            method = "greedy"
    items.sort(key=lambda x: -x[0])
    used = set()
    for s, a, b, c in items:
        if a in used or (b is not None and b in used):
            continue
        used.add(a)
        if c is None:
            used.add(b)
            links.append(dict(type=TYPE_END, i=a, j=b, score=s))
        else:
            links.append(dict(type=TYPE_T, i=a, edge=c["edge"], q=c["q"], kdense=c["kdense"],
                              snap=c["snap"], score=s))
    return links


# ---- writing links back to the graph ----
def _rdp(P, eps):
    P = np.asarray(P, float)
    if len(P) < 3:
        return P
    a, b = P[0], P[-1]; ab = b - a; L = np.linalg.norm(ab)
    if L < 1e-9:
        d = np.linalg.norm(P - a, axis=1)
    else:
        d = np.linalg.norm(np.cross(P - a, ab), axis=1) / L
    k = int(np.argmax(d))
    if d[k] > eps:
        return np.concatenate([_rdp(P[:k + 1], eps)[:-1], _rdp(P[k:], eps)], 0)
    return np.stack([a, b])


def bridge_polyline(p0, p1, m0=None, m1=None, step=0.005, rdp_eps=0.008):
    """Straight line or cubic Hermite (scaled end tangents m0, m1) from p0 to p1, 5 mm samples, RDP 8 mm."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    d = float(np.linalg.norm(p1 - p0))
    n = max(2, int(math.ceil(d / step)) + 1)
    s = np.linspace(0.0, 1.0, n)[:, None]
    if m0 is None or m1 is None:
        P = p0[None] + s * (p1 - p0)[None]
    else:
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1; h10 = s ** 3 - 2 * s ** 2 + s
        h01 = -2 * s ** 3 + 3 * s ** 2; h11 = s ** 3 - s ** 2
        P = h00 * p0[None] + h10 * m0[None] + h01 * p1[None] + h11 * m1[None]
    # clip only interior points (Hermite overshoot); ends must stay on their nodes even outside the map
    lo = np.minimum(np.minimum(p0, p1), [0.0, 0.0, 0.0]); hi = np.maximum(np.maximum(p0, p1), [NZ * ZBIN, MAP_L, MAP_L])
    P[1:-1] = np.clip(P[1:-1], lo, hi)
    P[0], P[-1] = p0, p1
    return _rdp(P, rdp_eps)


def _split_polyline(pl, q, eps=1e-6):
    """Split pl at the nearest segment to q -> (pl_a ending at q, pl_b starting at q, ia, ib, ins).

    q is inserted (ins=True) only if it does not coincide with an existing vertex.
    """
    a, b = pl[:-1], pl[1:]; ab = b - a
    L2 = (ab * ab).sum(1) + 1e-12
    t = np.clip(((q - a) * ab).sum(1) / L2, 0, 1)
    proj = a + t[:, None] * ab
    k = int(np.argmin(np.linalg.norm(proj - q, axis=1)))
    if np.linalg.norm(pl[k] - q) < eps:
        return pl[:k + 1], pl[k:], k + 1, k, False
    if np.linalg.norm(pl[k + 1] - q) < eps:
        return pl[:k + 2], pl[k + 1:], k + 2, k + 1, False
    return np.vstack([pl[:k + 1], q[None]]), np.vstack([q[None], pl[k + 1:]]), k + 1, k + 1, True


def _slice_profile(prof, n_old, ia, ib, ins, head):
    """Slice a per-vertex profile like _split_polyline (returned unchanged if its length does not match)."""
    if not isinstance(prof, list) or len(prof) != n_old:
        return prof
    if head:
        return prof[:ia] + ([prof[ia - 1]] if ins else [])
    return ([prof[ib]] if ins else []) + prof[ib:]


def apply_links(G, it, links, hermite_max_face=60.0):
    """Write decoded links into the graph: add bridge edges, split T targets at the join, remove nothing.

    Returns a graph dict in the apply_bev format; new edges carry linkd_score.
    """
    edges, ends = it["edges"], it["ends"]
    nodes = {n["id"]: dict(n) for n in G.get("nodes", [])}
    for n in nodes.values():
        n["pos"] = [float(x) for x in n["pos"]]
    next_nid = (max(nodes) + 1) if nodes else 0
    work = []                                  # working edges: dict(raw, pl, origin)
    for e in edges:
        w = dict(e["raw"]); w["polyline"] = [list(map(float, p)) for p in e["pl"]]
        w["u"], w["v"] = e["u"], e["v"]
        work.append(dict(raw=w, pl=e["pl"], origin=e["i"]))
    has_attr = any("p_low" in e["raw"] for e in edges)
    new_edges = []

    def _node_at(q, kind="junction"):
        nonlocal next_nid
        nid = next_nid; next_nid += 1
        nodes[nid] = dict(id=nid, pos=[float(x) for x in q], node_kind=kind)
        return nid

    for l in links:
        en = ends[l["i"]]
        ei = edges[en["edge"]]
        p0 = en["p"]
        if l["type"] == TYPE_END:
            enj = ends[l["j"]]; ej = edges[enj["edge"]]
            p1 = enj["p"]
            d = float(np.linalg.norm(p1 - p0))
            face = math.degrees(math.acos(float(np.clip(-(en["t3"] @ enj["t3"]), -1, 1))))
            if d < 1e-3:
                continue
            if face <= hermite_max_face:
                pl = bridge_polyline(p0, p1, en["t3"] * d, -enj["t3"] * d)
            else:
                pl = bridge_polyline(p0, p1)
            v_node = enj["node"]
            conf = min(ei["conf"], ej["conf"]); plow = min(ei["plow"], ej["plow"])
            r = 0.5 * (ei["r"] + ej["r"])
        else:
            q = np.asarray(l["q"], float)
            d = float(np.linalg.norm(q - p0))
            if d < 1e-3:
                continue
            pl = bridge_polyline(p0, q, en["t3"] * d, (q - p0))
            eb = edges[l["edge"]]
            conf = min(ei["conf"], eb["conf"]); plow = min(ei["plow"], eb["plow"])
            r = 0.5 * (ei["r"] + eb["r"])
            if l["snap"] >= 0 and l["snap"] in nodes:
                v_node = l["snap"]
            else:
                # split the working piece of the target edge nearest to q
                cands_w = [w for w in work if w["origin"] == l["edge"]]
                if not cands_w:
                    continue
                w = min(cands_w, key=lambda w: np.linalg.norm(w["pl"] - q, axis=1).min())
                plw = w["pl"]
                d_u, d_v = np.linalg.norm(plw[0] - q), np.linalg.norm(plw[-1] - q)
                if min(d_u, d_v) < 0.01:
                    v_node = w["raw"]["u"] if d_u <= d_v else w["raw"]["v"]
                    q = plw[0] if d_u <= d_v else plw[-1]
                    pl = bridge_polyline(p0, q, en["t3"] * d, (q - p0))
                else:
                    pa, pb, ia, ib, ins = _split_polyline(plw, q)
                    if len(pa) < 2 or len(pb) < 2:
                        continue                             # q at an end (normally caught by the 1 cm branch)
                    v_node = _node_at(pa[-1], "junction")
                    n_old = len(plw)
                    ra = dict(w["raw"]); rb = dict(w["raw"])
                    ra["polyline"] = [list(map(float, p)) for p in pa]; ra["v"] = v_node
                    rb["polyline"] = [list(map(float, p)) for p in pb]; rb["u"] = v_node
                    for key in ("radius_profile", "depth_profile"):
                        if key in w["raw"]:
                            ra[key] = _slice_profile(w["raw"][key], n_old, ia, ib, ins, True)
                            rb[key] = _slice_profile(w["raw"][key], n_old, ia, ib, ins, False)
                    for rr, pp in ((ra, pa), (rb, pb)):
                        if "length" in rr:
                            rr["length"] = float(np.linalg.norm(np.diff(pp, axis=0), axis=1).sum())
                    work.remove(w)
                    work.append(dict(raw=ra, pl=pa, origin=w["origin"]))
                    work.append(dict(raw=rb, pl=pb, origin=w["origin"]))
        ne = dict(u=en["node"], v=v_node, polyline=[list(map(float, p)) for p in pl],
                  radius_profile=[float(r)] * len(pl), linkd_score=float(l["score"]))
        ne["length"] = float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum())
        ne["depth_profile"] = [float(p[0]) for p in pl]
        if has_attr:
            ne["confidence"] = float(conf); ne["p_low"] = float(plow)
        new_edges.append(ne)
    out_edges = [w["raw"] for w in work] + new_edges
    deg = Counter()
    for i, e in enumerate(out_edges):
        e["id"] = i
        deg[e["u"]] += 1; deg[e["v"]] += 1
    for n in nodes.values():
        dn = deg[n["id"]]
        n["node_kind"] = "junction" if dn >= 3 else ("endpoint" if dn <= 1 else "via")
    return {"nodes": [nodes[k] for k in sorted(nodes)], "edges": out_edges}


def merge_degree2(G):
    """Merge the two edges at every degree-2 node so nodes are only endpoints or junctions again.

    Profiles are concatenated, confidence is length-weighted, p_low is the min and lengths add up.
    """
    nodes = {n["id"]: dict(n) for n in G.get("nodes", [])}
    edges = [dict(e) for e in G.get("edges", [])]
    inc = {}
    for e in edges:
        inc.setdefault(e["u"], []).append(e); inc.setdefault(e["v"], []).append(e)

    def _orient(e, end_node):
        """(polyline, radius, depth, other node) oriented to end at end_node."""
        pl = [list(p) for p in e["polyline"]]
        rp = list(e.get("radius_profile") or [0.04]); dp = list(e.get("depth_profile") or [])
        if len(rp) != len(pl):
            rp = [float(np.mean(rp))] * len(pl)
        if len(dp) != len(pl):
            dp = [float(p[0]) for p in pl]
        if e["v"] == end_node:
            return pl, rp, dp, e["u"]
        return pl[::-1], rp[::-1], dp[::-1], e["v"]

    changed = True
    while changed:
        changed = False
        for nid in list(nodes):
            es = [e for e in inc.get(nid, []) if e in edges]
            if len(es) != 2 or es[0] is es[1] or es[0]["u"] == es[0]["v"] or es[1]["u"] == es[1]["v"]:
                continue
            a, b = es
            pa, ra, da, ua = _orient(a, nid)                 # a ends at nid
            pb, rb, db, vb = _orient(b, nid)
            pb, rb, db = pb[::-1], rb[::-1], db[::-1]        # b starts at nid
            if ua == vb or ua == nid or vb == nid:
                continue                                     # merging would make a self-loop
            La = float(a.get("length") or np.linalg.norm(np.diff(np.asarray(pa), axis=0), axis=1).sum())
            Lb = float(b.get("length") or np.linalg.norm(np.diff(np.asarray(pb), axis=0), axis=1).sum())
            m = dict(a)
            m.update(u=ua, v=vb, polyline=pa + pb[1:], radius_profile=ra + rb[1:], depth_profile=da + db[1:],
                     length=La + Lb)
            if "confidence" in a or "confidence" in b:
                ca, cb = float(a.get("confidence", 1.0)), float(b.get("confidence", 1.0))
                m["confidence"] = (ca * La + cb * Lb) / max(La + Lb, 1e-9)
                m["p_low"] = min(float(a.get("p_low", ca)), float(b.get("p_low", cb)))
            m.pop("linkd_score", None)
            edges = [e for e in edges if e is not a and e is not b] + [m]
            for k in (ua, vb):
                inc[k] = [e for e in inc.get(k, []) if e is not a and e is not b] + [m]
            inc.pop(nid, None); nodes.pop(nid, None)
            changed = True
            break
    deg = Counter()
    for i, e in enumerate(edges):
        e["id"] = i; deg[e["u"]] += 1; deg[e["v"]] += 1
    for n in nodes.values():
        n["node_kind"] = "junction" if deg[n["id"]] >= 3 else "endpoint"
    return {"nodes": [nodes[k] for k in sorted(nodes)], "edges": edges}


# ---- edge attributes from survey fields ----
def derive_attrs_from_occ(G, occ, R=None, step=GT_STEP):
    """Edge confidence (mean), p_low (10th percentile), length and depth_profile from the occupancy field.

    occ and optional R (radius field) are (Z, Y, X) voxel grids at VOXL; R is sampled at vertices and
    values <= 0 keep the old radius. Returns a new dict.
    """
    occ = np.asarray(occ)
    G2 = dict(G); out = []
    for e in G.get("edges", []):
        e2 = dict(e)
        pl = np.asarray(e.get("polyline") or [], float)
        if pl.ndim == 2 and len(pl) >= 2:
            dp = _densify(pl, step)
            iz = np.clip(np.floor(dp[:, 0] / VOXL).astype(int), 0, occ.shape[0] - 1)
            iy = np.clip(np.floor(dp[:, 1] / VOXL).astype(int), 0, occ.shape[1] - 1)   # the field's own extent (448 px on a 2 m survey)
            ix = np.clip(np.floor(dp[:, 2] / VOXL).astype(int), 0, occ.shape[2] - 1)
            v = occ[iz, iy, ix].astype(np.float32)
            e2["confidence"] = float(v.mean()); e2["p_low"] = float(np.percentile(v, 10))
            e2["length"] = float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum())
            e2["depth_profile"] = [float(z) for z in pl[:, 0]]
            if R is not None:
                vz = np.clip(np.floor(pl[:, 0] / VOXL).astype(int), 0, R.shape[0] - 1)
                vy = np.clip(np.floor(pl[:, 1] / VOXL).astype(int), 0, np.shape(R)[1] - 1)
                vx = np.clip(np.floor(pl[:, 2] / VOXL).astype(int), 0, np.shape(R)[2] - 1)
                rr = np.asarray(R)[vz, vy, vx].astype(np.float32)
                old = e.get("radius_profile") or [0.04]
                old = list(old) + [old[-1]] * (len(pl) - len(old)) if len(old) < len(pl) else old[:len(pl)]
                e2["radius_profile"] = [float(r) if r > 0 else float(o) for r, o in zip(rr, old)]
        out.append(e2)
    G2["edges"] = out
    return G2


def transfer_attrs_from_graph(G, src, tol=GT_TOL, step=GT_STEP):
    """Fallback without fields: copy confidence, p_low and radius from src by nearest dense points.

    Edges with under 30% of points within tol (segments added by the Completer) get 0.5.
    """
    S = prep_edges(src, "auto")
    if not S:
        return G
    pts = np.concatenate([e["dense"] for e in S]); lab = np.concatenate([np.full(len(e["dense"]), e["i"]) for e in S])
    tree = cKDTree(pts)
    G2 = dict(G); out = []
    for e in G.get("edges", []):
        e2 = dict(e)
        pl = np.asarray(e.get("polyline") or [], float)
        if pl.ndim == 2 and len(pl) >= 2:
            dp = _densify(pl, step)
            d, j = tree.query(dp, distance_upper_bound=tol)
            hit = np.isfinite(d)
            if hit.mean() >= 0.3:
                ids = lab[j[hit]]
                e2["confidence"] = float(np.mean([S[i]["conf"] for i in ids]))
                e2["p_low"] = float(np.mean([S[i]["plow"] for i in ids]))
                e2["radius_profile"] = [float(np.mean([S[i]["r"] for i in ids]))] * len(pl)
            else:
                e2["confidence"] = 0.5; e2["p_low"] = 0.5
            e2["length"] = float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum())
            e2["depth_profile"] = [float(z) for z in pl[:, 0]]
        out.append(e2)
    G2["edges"] = out
    return G2


# ---- end to end on one graph ----
@torch.no_grad()
def score_item(model, bev, it, x_raster, device="cpu"):
    """-> probs (n, K+1) numpy softmax."""
    n = len(it["ends"])
    if n == 0:
        return np.zeros((0, K + 1), np.float32)
    Fm, P = bev.run(x_raster)
    pts = torch.from_numpy(it["pts"]).reshape(n * (K + 1), NS, 3)
    bf = bev.sample(Fm, P, pts).reshape(n, K + 1, NS, bev.f_dim)
    geo = torch.from_numpy(it["geo"]).to(device)
    ctx = torch.from_numpy(it["ctx"]).to(device)
    types = torch.from_numpy(it["types"]).to(device)
    mask = torch.from_numpy(it["mask"]).to(device)
    logits = model(geo, ctx, bf.to(device), types, mask)
    return torch.softmax(logits, -1).cpu().numpy()


def link_graph(G, model, bev, bev_source=None, device="cpu", thr=0.5, method="greedy",
               attr_mode="auto", passes=1, track_extend=False):
    """Link a graph; returns (graph, number of links).

    bev_source is the graph rasterized for BEV input (default G). With track_extend, degree-2 nodes are
    merged after each pass so linked fragments are refit as longer tracks with narrower gates.
    """
    # Use the lean 27-channel layout when the Completer expects it. The topology layout has the same
    # channel count as the default one, so the caller marks it with bev.topo = True.
    x = rasterize_bev_input(bev_source if bev_source is not None else G,
                            lean=(getattr(bev, "in_ch", None) == IN_CH_LEAN),
                            topo=bool(getattr(bev, "topo", False)))
    cur = G
    n_links = 0
    for _ in range(max(1, passes)):
        it = build_item_tensors(cur, attr_mode)
        if not it["ends"]:
            break
        probs = score_item(model, bev, it, x, device)
        links = decode_links(it, probs, thr=thr, method=method)
        if not links:
            break
        cur = apply_links(cur, it, links)
        if track_extend:
            cur = merge_degree2(cur)
        n_links += len(links)
    return cur, n_links
