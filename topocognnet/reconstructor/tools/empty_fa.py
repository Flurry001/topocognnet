"""False alarms on empty patches: predicted centerline length that falls inside empty patch cores.

An empty patch has `map.empty_patch=True` in its manifest (no pipe in the core; pipes in the halo are ignored).
Per map: empty cell count, empty area (m^2), false pipe length (m), length per m^2, fraction of cells hit.

  python topocognnet/reconstructor/tools/empty_fa.py --graphs <dir> --suffix _swgraph.json --maps map_env3_100 ... [--out x.json]
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np

PATCH = 0.32

def densify(pl, step=0.01):
    pl = np.asarray(pl, float); out = []
    for i in range(len(pl) - 1):
        d = pl[i + 1] - pl[i]; n = max(int(np.linalg.norm(d) / step), 1)
        for k in range(n): out.append(pl[i] + d * k / n)
    out.append(pl[-1]); return np.asarray(out)

def empty_cells(M: str, maps_root: str = "data/maps"):
    cells = []
    for mf in glob.glob(f"{maps_root}/{M}/patches/*/manifest.json"):
        m = json.load(open(mf))["extra_metadata"]["map"]
        if m.get("empty_patch"):
            cells.append(tuple(m["patch"]))
    return cells

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, required=True); ap.add_argument("--suffix", default="_swgraph.json")
    ap.add_argument("--maps", nargs="+", required=True); ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--maps-root", default="data/maps", help="map tree holding <map>/patches/*/manifest.json (data/maps_full for the full-coverage rerun)")
    a = ap.parse_args()
    rows = []
    for M in a.maps:
        cells = empty_cells(M, a.maps_root)
        if not cells: continue
        f = a.graphs / f"{M}{a.suffix}"
        if not f.exists(): print(f"!! missing {f}"); continue
        g = json.load(open(f)); L = 0.0; hit = set()
        for e in g["edges"]:
            if len(e.get("polyline") or []) < 2: continue
            P = densify(e["polyline"])
            cy = np.floor(P[:, 1] / PATCH).astype(int); cx = np.floor(P[:, 2] / PATCH).astype(int)
            inside = np.array([(int(y), int(x)) in set(cells) for y, x in zip(cy, cx)])
            L += float(inside.sum()) * 0.01
            for y, x in zip(cy[inside], cx[inside]): hit.add((int(y), int(x)))
        area = len(cells) * PATCH * PATCH
        rows.append(dict(map=M, n_empty=len(cells), area_m2=area, false_len_m=L, false_len_per_m2=L / area, frac_cells_with_fa=len(hit) / len(cells)))
    if rows:
        tot_L = sum(r["false_len_m"] for r in rows); tot_A = sum(r["area_m2"] for r in rows)
        summ = dict(n_maps=len(rows), n_empty=sum(r["n_empty"] for r in rows), false_len_m=tot_L, false_len_per_m2=tot_L / tot_A,
                    frac_cells_with_fa=float(np.mean([r["frac_cells_with_fa"] for r in rows])))
        print(json.dumps(summ))
        if a.out: json.dump(dict(summary=summ, rows=rows), open(a.out, "w"), indent=1)
    else:
        print("no empty patches found")

if __name__ == "__main__":
    main()
