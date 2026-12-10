"""Centerline smoothing of Graph Refiner graphs.

Per edge: calibrate the cross-track noise sigma on straight runs, drop outliers by neighbour
consensus, break at sharp corners, and fit each run with a smoothing spline (s = m * sigma^2).

Usage:
    from topocognnet.refiner.smooth_centerline import smooth_graph
    graph = smooth_graph(graph)                       # same dict schema, ids and connectivity kept
"""
from __future__ import annotations

import numpy as np

# -- low-level geometry -------------------------------------------------------


def _line_fit(P):
    """Total-least-squares line through P -> (centroid, unit direction)."""
    P = np.asarray(P, float)
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    return c, vt[0]


def _perp(p, c, u):
    """Perpendicular distance of point p from the line (c, u)."""
    d = np.asarray(p, float) - c
    return float(np.linalg.norm(d - (d @ u) * u))


def _segment_rms(P, sigma, k=2.0):
    """Split ordered points into the fewest straight runs with RMS line residual <= k*sigma.

    Using the whole-run RMS rather than the max deviation keeps a single spike from making a corner."""
    tol = k * sigma + 1e-4
    splits = []

    def rec(i, j):
        if j - i < 2:
            return
        c, u = _line_fit(P[i:j + 1])
        d = np.array([_perp(P[m], c, u) for m in range(i, j + 1)])
        if np.sqrt(np.mean(d ** 2)) <= tol:
            return
        m = i + int(np.argmax(d))
        if m in (i, j):
            m = (i + j) // 2
        rec(i, m); splits.append(m); rec(m, j)

    rec(0, len(P) - 1)
    return np.array(sorted({0, len(P) - 1, *splits}))


def _calibrate_sigma(P, sigma0=0.004, k=2.0, lo=0.0015, hi=0.02, iters=2):
    """Cross-track noise, calibrated on the chain's own straight runs."""
    sigma = sigma0
    for _ in range(iters):
        bp = _segment_rms(P, sigma, k)
        rms = []
        for r in range(len(bp) - 1):
            Q = P[bp[r]:bp[r + 1] + 1]
            if len(Q) >= 6:
                c, u = _line_fit(Q)
                rms.append(np.sqrt(np.mean([_perp(q, c, u) ** 2 for q in Q])))
        if rms:
            sigma = float(np.clip(np.median(rms), lo, hi))
    return float(np.clip(sigma, lo, hi))


def _is_outlier(P, i, sigma, w=3, collin=2.0, off=4.0):
    """Outlier if its neighbours are collinear and it lies off their line (so corners are kept)."""
    lo, hi = max(0, i - w), min(len(P), i + w + 1)
    idx = [j for j in range(lo, hi) if j != i]
    if len(idx) < 3:
        return False
    c, u = _line_fit(P[idx])
    nbr = np.sqrt(np.mean([_perp(P[j], c, u) ** 2 for j in idx]))
    return nbr < collin * sigma and _perp(P[i], c, u) > off * sigma


def _find_corners(P, sigma, w=0.3, min_gap=0.2, ang_deg=20.0, gain=2.0):
    """Sharp corners: two lines over a +-w arc window beat one line by > gain*sigma and turn > ang_deg.

    Gentle curves are not flagged. Corners closer than min_gap of arc length are suppressed."""
    n = len(P)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    score = np.zeros(n)
    for i in range(2, n - 2):
        Lm = (s >= s[i] - w) & (s < s[i]); Rm = (s > s[i]) & (s <= s[i] + w)
        if Lm.sum() < 3 or Rm.sum() < 3:
            continue
        cl, ul = _line_fit(P[Lm]); cr, ur = _line_fit(P[Rm])
        ang = np.degrees(np.arccos(abs(np.clip(ul @ ur, -1, 1))))
        both = Lm | Rm; both[i] = True
        c1, u1 = _line_fit(P[both])
        r1 = np.sqrt(np.mean([_perp(p, c1, u1) ** 2 for p in P[both]]))
        two = [_perp(p, cl, ul) for p in P[Lm]] + [_perp(p, cr, ur) for p in P[Rm]]
        r2 = np.sqrt(np.mean(np.square(two)))
        if r1 - r2 > gain * sigma and ang > ang_deg:
            score[i] = r1 - r2
    corners = []
    for i in np.argsort(-score):
        if score[i] <= 0:
            break
        if all(abs(s[i] - s[c]) >= min_gap for c in corners):
            corners.append(int(i))
    return sorted(corners)


def _fit_run(P, sigma, npoints):
    """Noise-matched smoothing spline: s = m*sigma^2 makes the residual RMS land on sigma."""
    from scipy.interpolate import splprep, splev
    if len(P) < 4:
        return P
    try:
        k = 3 if len(P) > 3 else len(P) - 1
        tck, _ = splprep(P.T, s=len(P) * sigma ** 2, k=k)
        out = np.stack(splev(np.linspace(0, 1, npoints), tck), axis=1)
        return np.clip(out, P.min(0) - 0.05, P.max(0) + 0.05)
    except Exception:
        return P


# -- arc-length helpers -------------------------------------------------------


def _arc(P):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def _resample(P, step):
    """Uniform arc-length resampling (linear interpolation)."""
    P = np.asarray(P, float)
    s = _arc(P)
    if s[-1] < 1e-9:
        return P
    n = max(int(round(s[-1] / step)), 1)
    t = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])], axis=1)


def _anchor(Q, a, b, taper=0.15):
    """Pull the fitted curve back onto the original endpoints a, b with a linear taper."""
    Q = np.asarray(Q, float).copy()
    s = _arc(Q); L = s[-1]
    if L < 1e-9:
        return np.vstack([a, b])
    t = min(taper, L / 2.0)
    da = np.asarray(a, float) - Q[0]
    db = np.asarray(b, float) - Q[-1]
    wa = np.clip(1.0 - s / max(t, 1e-9), 0.0, 1.0)[:, None]
    wb = np.clip(1.0 - (L - s) / max(t, 1e-9), 0.0, 1.0)[:, None]
    Q = Q + wa * da + wb * db
    Q[0] = a; Q[-1] = b
    return Q


def _resample_profile(rp, P_old, P_new):
    """Carry radius_profile from the old vertices onto the new ones by arc-length fraction."""
    rp = np.asarray(rp, float)
    if rp.size == 0:
        return [0.02] * len(P_new)
    if rp.size == 1:
        return [float(rp[0])] * len(P_new)
    so = _arc(P_old); sn = _arc(P_new)
    so = so / max(so[-1], 1e-9); sn = sn / max(sn[-1], 1e-9)
    xo = np.linspace(0.0, 1.0, len(rp)) if len(rp) != len(P_old) else so
    return [float(v) for v in np.interp(sn, xo, rp)]


# -- public API ---------------------------------------------------------------


def smooth_polyline(P, res=0.04, dens=0.02, sigma0=0.004, sigma_lo=0.0015, sigma_hi=0.02,
                    corner_win=0.3, corner_gap=0.2, corner_ang=20.0, corner_gain=2.0,
                    reject_outliers=True, anchor=True, taper=0.15, min_pts=4):
    """Denoise one ordered centerline.  Returns the smoothed points (>=2)."""
    P0 = np.asarray(P, float)
    if len(P0) < min_pts:
        return P0
    a, b = P0[0].copy(), P0[-1].copy()

    sigma = _calibrate_sigma(P0, sigma0=sigma0, lo=sigma_lo, hi=sigma_hi)

    Q = P0
    if reject_outliers:
        keep = np.array([not _is_outlier(Q, i, sigma) for i in range(len(Q))])
        keep[0] = keep[-1] = True                      # endpoints are the graph's nodes
        Q = Q[keep]
    if len(Q) >= 2:
        Q = Q[np.concatenate([[True], np.linalg.norm(np.diff(Q, axis=0), axis=1) > 5e-4])]
    if len(Q) < min_pts:
        return P0

    # splprep weights points, not arc length, so resample uniformly; sigma stays calibrated on P0
    D = _resample(Q, dens) if dens and dens > 0 else Q
    if len(D) < min_pts:
        D = Q
    if len(D) < min_pts:
        return P0

    bp = [0, *_find_corners(D, sigma, w=corner_win, min_gap=corner_gap,
                            ang_deg=corner_ang, gain=corner_gain), len(D) - 1]
    s = _arc(D)
    out = []
    for r in range(len(bp) - 1):
        run = D[bp[r]:bp[r + 1] + 1]
        npts = max(4, int((s[bp[r + 1]] - s[bp[r]]) / res))
        seg = _fit_run(run, sigma, npts)
        out.append(seg if r == 0 else seg[1:])         # sharp join at the corner
    R = np.vstack(out)
    if len(R) < 2:
        return P0
    if anchor:
        R = _anchor(R, a, b, taper=taper)
    return R


def retarget_nodes(graph: dict) -> dict:
    """Move each node to the mean of its incident smoothed endpoints and snap them to it.

    This avoids dragging every curve back to the noisy node, which would put a kink at each node."""
    edges = [dict(e) for e in graph.get("edges", [])]
    acc: dict = {}
    for e in edges:
        P = e.get("polyline") or []
        if len(P) < 2:
            continue
        acc.setdefault(e["u"], []).append(P[0])
        acc.setdefault(e["v"], []).append(P[-1])
    pos = {k: np.mean(np.asarray(v, float), 0) for k, v in acc.items()}
    for e in edges:
        P = np.asarray(e.get("polyline") or [], float)
        if len(P) < 2:
            continue
        if e["u"] in pos:
            P[0] = pos[e["u"]]
        if e["v"] in pos:
            P[-1] = pos[e["v"]]
        e["polyline"] = [[float(x) for x in q] for q in P]
    nodes = [dict(n, pos=[float(x) for x in pos[n["id"]]]) if n["id"] in pos else dict(n)
             for n in graph.get("nodes", [])]
    return {"nodes": nodes, "edges": edges}


def smooth_graph(graph: dict, min_len: float = 0.06, retarget: bool = True, **kw) -> dict:
    """Smooth every edge polyline; no edge is created, merged or dropped.

    retarget=True moves nodes to the consensus of their smoothed endpoints; retarget=False keeps
    node coordinates fixed (``anchor`` taper)."""
    kw.setdefault("anchor", not retarget)
    out = {"nodes": list(graph.get("nodes", [])), "edges": []}
    for e in graph.get("edges", []):
        e2 = dict(e)
        P = np.asarray(e.get("polyline") or [], float)
        if len(P) >= 2 and float(_arc(P)[-1]) >= min_len:
            R = smooth_polyline(P, **kw)
            if len(R) >= 2:
                e2["polyline"] = [[float(x) for x in q] for q in R]
                e2["radius_profile"] = _resample_profile(e.get("radius_profile") or [], P, R)
        out["edges"].append(e2)
    return retarget_nodes(out) if retarget else out
