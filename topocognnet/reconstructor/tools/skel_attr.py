"""Add centerline attributes to existing skeleton graphs (<map>_skelgraph.json) without changing their geometry.

  attr   : sample the fused occupancy along each edge for confidence, p_low, length and depth_profile;
           with --extra also radius_profile, n_obs and disagree from the R/cnt/var fields.
  verify : check that <out> keeps the nodes and polylines of <src>, and print a summary.

  python topocognnet/reconstructor/tools/skel_attr.py attr   --src runs/sw/reconstructor/test/occ --out runs/sw/reconstructor/test/attr map_env1_000
  python topocognnet/reconstructor/tools/skel_attr.py verify --src runs/sw/reconstructor/test/occ --out runs/sw/reconstructor/test/attr map_env1_000 ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

VOX = 0.005
STEP = 0.005                      # densification step (m)
OCC_CLIP = (47, 799, 799)         # valid occ region is [:, :800, :800]
R_CLIP = (0.01, 0.08)


def dense_points(pl: np.ndarray, step: float = STEP) -> np.ndarray:
    pl = np.asarray(pl, float)
    if len(pl) < 2:
        return pl
    out = []
    for i in range(len(pl) - 1):
        seg = pl[i + 1] - pl[i]
        n = max(int(np.ceil(np.linalg.norm(seg) / step)), 1)
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        out.append(pl[i] + t * seg)
    out.append(pl[-1:])
    return np.concatenate(out)


def vox_index(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Meters to clipped voxel indices floor(p/VOX). pts is (N,3) in (z,y,x)."""
    idx = np.floor(np.asarray(pts, float) / VOX).astype(np.int64)
    iz = np.clip(idx[:, 0], 0, OCC_CLIP[0])
    iy = np.clip(idx[:, 1], 0, OCC_CLIP[1])
    ix = np.clip(idx[:, 2], 0, OCC_CLIP[2])
    return iz, iy, ix


def arc_length(pl: np.ndarray) -> float:
    pl = np.asarray(pl, float)
    if len(pl) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum())


def attribute_graph(g: dict, occ: np.ndarray, extra: dict | None = None) -> dict:
    """Add attributes to the edges and nodes of g in place. occ is (48,H,W) float32."""
    for e in g["edges"]:
        pl = np.asarray(e["polyline"], float)
        dp = dense_points(pl)
        iz, iy, ix = vox_index(dp)
        vals = occ[iz, iy, ix]
        e["confidence"] = float(vals.mean())
        e["p_low"] = float(np.percentile(vals, 10))
        e["length"] = arc_length(pl)
        e["depth_profile"] = [float(p[0]) for p in e["polyline"]]
        if extra is not None:
            vz, vy, vx = vox_index(pl)
            # clip in float64: float32 cannot hold 0.01 exactly and would land just below the bound
            r = np.clip(np.asarray(extra["R"][vz, vy, vx], np.float64), R_CLIP[0], R_CLIP[1])
            e["radius_profile"] = [float(x) for x in r]
            e["n_obs"] = float(extra["cnt"][iy, ix].mean())
            e["disagree"] = float(extra["var"][iz, iy, ix].mean())
    for n in g["nodes"]:
        iz, iy, ix = vox_index(np.asarray([n["pos"]], float))
        n["confidence"] = float(occ[iz[0], iy[0], ix[0]])
    return g


def run_attr(src: Path, out: Path, maps: list[str], extra_dir: Path | None):
    out.mkdir(parents=True, exist_ok=True)
    for M in maps:
        g = json.loads((src / f"{M}_skelgraph.json").read_text())
        occ = np.load(src / f"{M}_topofield_swocc.npz")["occ"].astype(np.float32)
        extra = None
        if extra_dir is not None:
            z = np.load(extra_dir / f"{M}_topofield_extra.npz")
            extra = {"R": z["R"].astype(np.float32), "cnt": z["cnt"].astype(np.float32),
                     "var": z["var"].astype(np.float32)}
        attribute_graph(g, occ, extra)
        (out / f"{M}_skelgraph.json").write_text(json.dumps(g))
        print(f"[attr] {M}: edges={len(g['edges'])} nodes={len(g['nodes'])}", flush=True)


def run_verify(src: Path, out: Path, maps: list[str], extra_dir: Path | None):
    conf, plow, nobs, disag = [], [], [], []
    n_edges = n_nodes = 0
    for M in maps:
        a = json.loads((src / f"{M}_skelgraph.json").read_text())
        b = json.loads((out / f"{M}_skelgraph.json").read_text())
        assert len(a["edges"]) == len(b["edges"]), f"{M}: edge count {len(a['edges'])} != {len(b['edges'])}"
        assert len(a["nodes"]) == len(b["nodes"]), f"{M}: node count {len(a['nodes'])} != {len(b['nodes'])}"
        for ea, eb in zip(a["edges"], b["edges"]):
            assert ea["polyline"] == eb["polyline"], f"{M}: edge {ea['id']} polyline differs"
            assert (ea["id"], ea["u"], ea["v"]) == (eb["id"], eb["u"], eb["v"]), f"{M}: edge {ea['id']} endpoints differ"
            for k in ("confidence", "p_low", "length", "depth_profile"):
                assert k in eb, f"{M}: edge {ea['id']} missing {k}"
            assert 0.0 <= eb["confidence"] <= 1.0 and 0.0 <= eb["p_low"] <= 1.0, \
                f"{M}: edge {ea['id']} confidence/p_low out of range"
            assert len(eb["depth_profile"]) == len(eb["polyline"]), f"{M}: edge {ea['id']} depth_profile length mismatch"
            if extra_dir is not None:
                assert len(eb["radius_profile"]) == len(eb["polyline"]), f"{M}: edge {ea['id']} radius_profile length mismatch"
                _eps = 1e-9   # float rounding at the clip bounds
                assert all(R_CLIP[0] - _eps <= r <= R_CLIP[1] + _eps for r in eb["radius_profile"]), f"{M}: edge {ea['id']} radius out of range"
                assert "n_obs" in eb and "disagree" in eb, f"{M}: edge {ea['id']} missing n_obs/disagree"
                nobs.append(eb["n_obs"]); disag.append(eb["disagree"])
            else:
                assert ea["radius_profile"] == eb["radius_profile"], f"{M}: edge {ea['id']} radius_profile was modified"
            conf.append(eb["confidence"]); plow.append(eb["p_low"])
        for na, nb in zip(a["nodes"], b["nodes"]):
            assert na["pos"] == nb["pos"] and na["id"] == nb["id"], f"{M}: node {na['id']} differs"
            assert na.get("node_kind") == nb.get("node_kind"), f"{M}: node {na['id']} node_kind differs"
        n_edges += len(a["edges"]); n_nodes += len(a["nodes"])
        print(f"[verify] {M}: OK edges={len(a['edges'])} nodes={len(a['nodes'])}", flush=True)
    conf = np.asarray(conf); plow = np.asarray(plow)
    msg = (f"[verify] SUMMARY maps={len(maps)} edges_total={n_edges} nodes_total={n_nodes} "
           f"confidence_median={np.median(conf):.4f} p_low_median={np.median(plow):.4f} "
           f"confidence>=0.9: {float((conf >= 0.9).mean()):.3f}")
    if nobs:
        msg += f" n_obs_median={np.median(nobs):.2f} disagree_median={np.median(disag):.5f}"
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["attr", "verify"])
    ap.add_argument("--src", type=Path, required=True, help="directory with <map>_skelgraph.json and <map>_topofield_swocc.npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", type=Path, default=None,
                    help="directory with <map>_topofield_extra.npz (R/cnt/var) for radius_profile, n_obs and disagree")
    ap.add_argument("maps", nargs="+")
    args = ap.parse_args()
    if args.mode == "attr":
        run_attr(args.src, args.out, args.maps, args.extra)
    else:
        run_verify(args.src, args.out, args.maps, args.extra)


if __name__ == "__main__":
    main()
