"""Metric graph-geometry helpers shared by data, models, and adapters."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def as_points(points: Iterable[Iterable[float]]) -> np.ndarray:
    arr = np.asarray(list(points), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"expected [N,3] points, got {arr.shape}")
    return arr


def unit(vector: Iterable[float]) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-12 else np.zeros(3, dtype=np.float64)


def polyline_length(polyline: Iterable[Iterable[float]]) -> float:
    pts = as_points(polyline)
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def curvature_max(polyline: Iterable[Iterable[float]]) -> float:
    pts = as_points(polyline)
    if len(pts) < 3:
        return 0.0
    out = 0.0
    for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:]):
        u, v = unit(b - a), unit(c - b)
        seg = max((np.linalg.norm(b - a) + np.linalg.norm(c - b)) * 0.5, 1e-9)
        angle = math.acos(float(np.clip(np.dot(u, v), -1.0, 1.0)))
        out = max(out, angle / seg)
    return float(out)


def outgoing_direction(polyline: list[list[float]], from_start: bool) -> list[float]:
    pts = as_points(polyline)
    if len(pts) < 2:
        return [0.0, 0.0, 0.0]
    direction = pts[1] - pts[0] if from_start else pts[-2] - pts[-1]
    return unit(direction).astype(float).tolist()


def angle_descriptor(directions: list[list[float]], bins: int = 12) -> list[float]:
    """Rotation-invariant histogram of pairwise outlet angles in [0, pi]."""
    hist = np.zeros(bins, dtype=np.float64)
    dirs = [unit(d) for d in directions if np.linalg.norm(d) > 1e-12]
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            angle = math.acos(float(np.clip(np.dot(dirs[i], dirs[j]), -1.0, 1.0)))
            idx = min(int(angle / math.pi * bins), bins - 1)
            hist[idx] += 1.0
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist.astype(float).tolist()


def point_segment_distance(point: Iterable[float], a: Iterable[float], b: Iterable[float]) -> float:
    p, x, y = map(lambda z: np.asarray(z, dtype=np.float64), (point, a, b))
    d = y - x
    denom = float(np.dot(d, d))
    t = 0.0 if denom < 1e-12 else float(np.clip(np.dot(p - x, d) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (x + t * d)))


def resample_segment(a: Iterable[float], b: Iterable[float], n: int = 9) -> list[list[float]]:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return [((1.0 - t) * a + t * b).tolist() for t in np.linspace(0.0, 1.0, n)]

