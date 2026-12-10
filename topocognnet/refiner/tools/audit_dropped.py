"""Audit the edges removed by ``prune_spurs --dump-dropped`` against ground truth (offline audit only).

Each removed edge is densely sampled and classified by its distance to GT:
  * ``near3``    at least 50% of samples within 3 cm of GT (lies on a true pipe)
  * ``godlike``  at least 80% of samples more than 6 cm from GT (an oracle pruner would remove it too)

Usage::

    python -m topocognnet.refiner.tools.audit_dropped <dropped_dir> [--pattern map_env3_0??]

``<dropped_dir>`` holds the ``<map>_dropped.json`` polyline lists; GT is read from
``<--gtroot>/<map>/gt_graph.json``.
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.spatial import cKDTree

from topocognnet.refiner.prune_spurs import _arclen, _densify

NEAR, FAR = 0.03, 0.06


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="output directory of prune_spurs --dump-dropped")
    ap.add_argument("--pattern", default="map_env3_0??", help="map name glob (default: the 40 Heavy-T test maps)")
    ap.add_argument("--gtroot", default="data/maps")
    a = ap.parse_args()

    n = near3_e = far6_e = 0
    ltot = near3_l = 0.0
    for f in sorted(glob.glob(os.path.join(a.dir, a.pattern + "_dropped.json"))):
        m = os.path.basename(f).replace("_dropped.json", "")
        gt = json.load(open(os.path.join(a.gtroot, m, "gt_graph.json")))
        G = np.concatenate([_densify(np.asarray(e["polyline"], float))
                            for e in gt["edges"] if e.get("polyline") and len(e["polyline"]) >= 2])
        t = cKDTree(G)
        for pl in json.load(open(f)):
            p = np.asarray(pl, float)
            L = _arclen(p)
            d = t.query(_densify(p))[0]
            n += 1
            ltot += L
            if (d <= NEAR).mean() >= 0.5:
                near3_e += 1
                near3_l += L
            if (d > FAR).mean() >= 0.8:
                far6_e += 1

    print(json.dumps(dict(dropped_edges=n, dropped_len=round(ltot, 2),
                          near3_edges=near3_e, near3_frac=round(near3_e / max(n, 1), 3),
                          near3_len=round(near3_l, 2),
                          godlike_edges=far6_e, godlike_frac=round(far6_e / max(n, 1), 3))))


if __name__ == "__main__":
    main()
