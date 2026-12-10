"""Aggregate the per-map ``map_battery`` json files in a directory into one line of summary metrics.

quality / corr / comp / apls / dice are per-map means; jF1 is computed from (tp, fp, fn) summed over all maps.

Usage::

    python -m topocognnet.refiner.tools.summ <eval_dir> [--pattern map_env3_0??] [--key reconstruction]
"""
import argparse
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="map_battery output directory")
    ap.add_argument("--pattern", default="map_*", help="map name glob")
    ap.add_argument("--key", default="reconstruction", help="model slot name in the map_battery output")
    a = ap.parse_args()

    fs = sorted(glob.glob(os.path.join(a.dir, a.pattern + ".json")))
    if not fs:
        raise SystemExit(f"no {a.pattern}.json under {a.dir}")

    r = []
    for f in fs:
        d = json.load(open(f))
        if a.key in d:
            r.append(d[a.key])
        elif len(d) == 1:                      # single slot: use it whatever its name
            r.append(next(iter(d.values())))
        else:
            raise SystemExit(f"{f}: key {a.key!r} not in {list(d)}")

    tp, fp, fn = np.array([x["junc"] for x in r]).sum(0)
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    f1 = 2 * P * R / max(P + R, 1e-9)

    def m(k):
        v = [x[k] for x in r if x.get(k) is not None]
        return round(float(np.mean(v)), 4) if v else None

    print(json.dumps(dict(n=len(fs), q=m("quality"), corr=m("corr"), comp=m("comp"), cldice=m("cldice"),
                          apls=m("apls"), jf1=round(float(f1), 4), dice=m("dice"),
                          junc=[int(tp), int(fp), int(fn)])))


if __name__ == "__main__":
    main()
