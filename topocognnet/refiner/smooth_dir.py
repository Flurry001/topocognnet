"""Run smooth_centerline.smooth_graph on every map graph in a directory.

  python -m topocognnet.refiner.smooth_dir <src_dir> <dst_dir> [glob]
"""
import glob
import json
import os
import sys

from topocognnet.refiner.smooth_centerline import smooth_graph


def main():
    src, dst = sys.argv[1], sys.argv[2]
    pat = sys.argv[3] if len(sys.argv) > 3 else "map_*"
    os.makedirs(dst, exist_ok=True)
    n = 0
    for f in sorted(glob.glob(os.path.join(src, pat + "_swgraph.json"))):
        g = json.load(open(f))
        json.dump(smooth_graph(g), open(os.path.join(dst, os.path.basename(f)), "w"))
        n += 1
    print(f"[smooth] {n} maps -> {dst}", flush=True)


if __name__ == "__main__":
    main()
