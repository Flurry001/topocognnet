"""Count interior gaps in predicted graphs against ground truth (evaluation only, not for the inference path).

GT edges are densified at ``--step`` (1 cm) and then clipped to the map frame. A GT point is covered when
it lies within ``--cov`` (3 cm) of the prediction. A run of uncovered points with covered points on both
sides (``--mode bounded``) and at least ``--minlen`` (8 cm) long is one gap; uncovered edge ends are not.

Usage::

    python -m topocognnet.refiner.tools.gapcount <graph_dir> [--suffix _swgraph.json] [--quiet]

``<graph_dir>`` holds ``<map><suffix>`` graph json files; GT is read from ``<--gtroot>/<map>/gt_graph.json``.
"""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np
from scipy.spatial import cKDTree

MAPM = 4.0


def _densify(p, step=0.01):
    out = []
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    for i, L in enumerate(seg):
        n = max(int(L / step), 1)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(p[i] + t * (p[i + 1] - p[i]))
    out.append(p[-1:])
    return np.concatenate(out)


def pred_points(graph, step=0.01):
    P = []
    for e in graph.get("edges", []):
        pl = e.get("polyline")
        if pl and len(pl) >= 2:
            P.append(_densify(np.asarray(pl, float), step))
    return np.concatenate(P) if P else np.zeros((0, 3))


def count_gaps(graph, gt, cov=0.03, minlen=0.08, mode="bounded", margin=0.15, step=0.01):
    P = pred_points(graph, step)
    if not len(P):
        return 0
    tree = cKDTree(P)
    n = 0
    for e in gt["edges"]:
        pl = e.get("polyline")
        if not pl or len(pl) < 2:
            continue
        # densify before clipping; clipping first creates false gaps at the frame border
        d = _densify(np.asarray(pl, float), step)
        inb = ((d[:, 1] >= 0) & (d[:, 1] <= MAPM) & (d[:, 2] >= 0) & (d[:, 2] <= MAPM))
        d = d[inb]
        if len(d) < 3:
            continue
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))])
        ok = tree.query(d)[0] <= cov
        if ok.sum() == 0:
            continue
        i = 0
        while i < len(ok):
            if ok[i]:
                i += 1; continue
            j = i
            while j < len(ok) and not ok[j]:
                j += 1
            long = (s[j - 1] - s[i]) >= minlen
            if mode == "bounded":
                inner = i > 0 and j < len(ok)
            else:   # interior: run is at least `margin` away from both edge ends
                inner = s[i] >= margin and (s[-1] - s[j - 1]) >= margin
            if inner and long:
                n += 1
            i = j
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="directory with <map><suffix> graph json files")
    ap.add_argument("--suffix", default="_swgraph.json")
    ap.add_argument("--pattern", default="map_env3_0??", help="map name glob (default: the 40 Heavy-T test maps)")
    ap.add_argument("--step", type=float, default=0.01, help="densify step in m (keep 0.01 for comparable counts)")
    ap.add_argument("--cov", type=float, default=0.03)
    ap.add_argument("--minlen", type=float, default=0.08)
    ap.add_argument("--mode", choices=["bounded", "interior"], default="bounded")
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--gtroot", default="data/maps")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    tot = 0
    for f in sorted(glob.glob(os.path.join(a.dir, a.pattern + a.suffix))):
        m = os.path.basename(f)[: -len(a.suffix)]
        gt = json.load(open(os.path.join(a.gtroot, m, "gt_graph.json")))
        k = count_gaps(json.load(open(f)), gt, a.cov, a.minlen, a.mode, a.margin, a.step)
        tot += k
        if not a.quiet:
            print(f"{m} {k}")
    print(f"TOTAL {tot}")


if __name__ == "__main__":
    main()
