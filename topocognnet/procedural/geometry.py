"""Render edge templates to 3D centerline polylines (z, y, x in meters), plus radius
profiles and corner fillets."""
from __future__ import annotations

import numpy as np

from .primitives import EdgeShape, EdgeTemplate


def _frame(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit (tangent, normal, binormal) frame along a -> b."""
    t = b - a
    L = float(np.linalg.norm(t))
    if L < 1e-9:
        return np.array([0., 1., 0.]), np.array([1., 0., 0.]), np.array([0., 0., 1.])
    t /= L
    aux = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    n = aux - np.dot(aux, t) * t
    n /= max(float(np.linalg.norm(n)), 1e-9)
    bn = np.cross(t, n)
    return t, n, bn


def render_polyline(
    pos_a: np.ndarray,            # (z, y, x), m
    port_a: np.ndarray,           # outgoing unit port direction at A
    pos_b: np.ndarray,
    port_b: np.ndarray,           # outgoing unit port direction at B
    template: EdgeTemplate,
    *,
    epsilon_m: float = 0.02,      # straight run along each port before the shaped middle
    n_samples: int = 24,
) -> np.ndarray:
    """Render an edge polyline [N, 3] that leaves each end along its port direction,
    so the incident directions at junctions match the ports."""
    a = np.asarray(pos_a, dtype=np.float64)
    b = np.asarray(pos_b, dtype=np.float64)
    pa = np.asarray(port_a, dtype=np.float64)
    pb = np.asarray(port_b, dtype=np.float64)

    a_anchor = a + epsilon_m * pa
    b_anchor = b + epsilon_m * pb

    mid = _render_mid(a_anchor, b_anchor, template, n_samples=n_samples)

    poly = np.vstack([a[None, :], a_anchor[None, :], mid, b_anchor[None, :], b[None, :]])
    poly = _dedup(poly)
    return poly


def _dedup(poly: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    keep = [poly[0]]
    for p in poly[1:]:
        if float(np.linalg.norm(p - keep[-1])) > eps:
            keep.append(p)
    return np.stack(keep)


def _render_mid(a: np.ndarray, b: np.ndarray, tmpl: EdgeTemplate,
                *, n_samples: int) -> np.ndarray:
    t_axis, n_axis, bn_axis = _frame(a, b)
    L = float(np.linalg.norm(b - a))
    ts = np.linspace(0.0, 1.0, n_samples)[1:-1]   # interior samples only
    if tmpl.shape in (EdgeShape.STRAIGHT, EdgeShape.REDUCER,
                       EdgeShape.MATERIAL_CHANGE):
        return np.array([a + s * (b - a) for s in ts])

    if tmpl.shape in (EdgeShape.GENTLE_CURVE, EdgeShape.S_CURVE):
        out = []
        for s in ts:
            base = a + s * (b - a)
            delta = np.zeros(3, dtype=np.float64)
            for (t_cp, oz, onorm, obin) in tmpl.control_points:
                # Gaussian weight around each control point
                w = float(np.exp(-((s - t_cp) ** 2) / max(0.02, 0.01)))
                delta = delta + w * (oz * np.array([1.0, 0.0, 0.0])
                                     + onorm * n_axis
                                     + obin * bn_axis)
            out.append(base + delta)
        return np.stack(out)

    if tmpl.shape == EdgeShape.L_BEND:
        mid_pt = a + 0.5 * (b - a) + 0.15 * L * n_axis
        first = np.array([a + s * (mid_pt - a) for s in ts[:len(ts) // 2]])
        second = np.array([mid_pt + s * (b - mid_pt) for s in ts[len(ts) // 2:]])
        return np.vstack([first, second])

    if tmpl.shape == EdgeShape.RISER:
        # Cosine ease in z; y and x stay linear.
        out = []
        for s in ts:
            base = a + s * (b - a)
            ease = 0.5 - 0.5 * np.cos(np.pi * s)
            z_new = a[0] + ease * (b[0] - a[0])
            base = np.array([z_new, base[1], base[2]])
            out.append(base)
        return np.stack(out)

    return np.array([a + s * (b - a) for s in ts])


def sample_radius_profile(polyline: np.ndarray, r_a: float, r_b: float
                          ) -> list[float]:
    n = polyline.shape[0]
    if n <= 1:
        return [r_a]
    # Linear in normalized arc length.
    seg_lens = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-9:
        return [r_a] * n
    ts = cum / total
    return [(1.0 - t) * r_a + t * r_b for t in ts]


def sample_depth_profile(polyline: np.ndarray) -> list[float]:
    return [float(p[0]) for p in polyline]


def fillet_polyline(polyline: np.ndarray,
                     fillet_radius_m: float = 0.04,
                     min_turn_cos: float = 0.92,
                     n_arc_samples: int = 6) -> np.ndarray:
    """Replace sharp interior corners of an (N, 3) polyline with quadratic Bezier arcs.
    Endpoints stay fixed because they sit on canonical nodes. Corners with turn cosine at
    least min_turn_cos are kept; fillet_radius_m (m) is capped by the neighboring segments."""
    pts = np.asarray(polyline, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        return pts.copy()
    out: list[np.ndarray] = [pts[0]]
    for i in range(1, len(pts) - 1):
        prev_pt, cur, next_pt = pts[i - 1], pts[i], pts[i + 1]
        v_in = cur - prev_pt
        v_out = next_pt - cur
        l_in = float(np.linalg.norm(v_in))
        l_out = float(np.linalg.norm(v_out))
        if l_in < 1e-9 or l_out < 1e-9:
            continue
        cos_turn = float(np.dot(v_in, v_out) / (l_in * l_out))
        if cos_turn >= min_turn_cos:
            out.append(cur)
            continue
        # Stay under half of each neighboring segment so arcs do not overlap.
        d = min(fillet_radius_m, 0.45 * min(l_in, l_out))
        if d < 1e-4:
            out.append(cur)
            continue
        d1 = -v_in / l_in      # toward prev
        d2 = v_out / l_out     # toward next
        p0 = cur + d1 * d
        p2 = cur + d2 * d
        p1 = cur
        ts = np.linspace(0.0, 1.0, n_arc_samples)
        arc = [(1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2 for t in ts]
        out.extend(arc)
    out.append(pts[-1])
    cleaned = [out[0]]
    for q in out[1:]:
        if float(np.linalg.norm(q - cleaned[-1])) > 1e-7:
            cleaned.append(q)
    return np.stack(cleaned, axis=0)
