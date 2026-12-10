"""Calibrate the non-geometric parts of the Corruption Injector from Patch Reconstructor outputs.

Fits a library of observed false detections with per-patch count models, a node-miss classifier,
the node-merge tolerance tau and the shortest traced edge length min_frag.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy.spatial import cKDTree
import joblib

from .align_pred import _resample, _frenet, _occlusion_of_points, N_PTS

_NODE_KINDS = ["ENDPOINT", "JUNCTION", "BOUNDARY", "STRUCTURE_PORT"]
NODE_FEAT = (["degree", "depth", "occlusion", "frontier", "local_density", "n_edges"]
             + [f"kind_{k}" for k in _NODE_KINDS])


def node_features(g, gt_polys):
    """Per GT node features: degree, depth, occlusion, frontier, density, edge count, kind."""
    deg = {}
    for e in g["edges"]:
        deg[e["u"]] = deg.get(e["u"], 0) + 1; deg[e["v"]] = deg.get(e["v"], 0) + 1
    n_e = float(len(g["edges"]))
    rows = []
    id_by_idx = {i: n["id"] for i, n in enumerate(g["nodes"])}
    for i, n in enumerate(g["nodes"]):
        pos = np.asarray(n["pos"], float)
        occ = _occlusion_of_points(pos[None], gt_polys, -1)
        dens = sum(1 for q in gt_polys if q.size and np.any(
            (np.abs(q[:, 1] - pos[1]) < 0.12) & (np.abs(q[:, 2] - pos[2]) < 0.12)))
        kind = n.get("node_kind", "ENDPOINT")
        rows.append([float(deg.get(id_by_idx[i], 0)), float(pos[0]), float(occ),
                     float(bool(n.get("frontier", False))), float(dens), n_e]
                    + [1.0 if kind == k else 0.0 for k in _NODE_KINDS])
    return np.array(rows, np.float32) if rows else np.zeros((0, len(NODE_FEAT)), np.float32)


def _nearest_pipe_frame(pt, gt_polys):
    """Return (dist, tangent) of the nearest GT pipe point to pt."""
    best_d, best_t = 1e9, np.array([0.0, 1.0, 0.0])
    for q in gt_polys:
        if len(q) < 2:
            continue
        d = np.linalg.norm(q - pt, axis=1); j = int(d.argmin())
        if d[j] < best_d:
            best_d = float(d[j])
            k = min(j, len(q) - 2)
            t = q[k + 1] - q[k]; n = np.linalg.norm(t)
            best_t = t / n if n > 1e-9 else best_t
    return best_d, best_t


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--archive", default="runs/corruption/capture")
    ap.add_argument("--out", default="runs/corruption")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.archive, "*/comparison.json")))
    if args.limit:
        files = files[: args.limit]

    lib = []            # per short false edge: [offset, length, radius, rel_angle, attached]
    lib_long = []       # per 3-30 cm false edge: same columns plus dz
    patchX, patch_cnt = [], []
    patch_cnt_long = []
    pred_nn, pred_len = [], []
    nodeX, node_miss = [], []

    for f in files:
        s = os.path.basename(os.path.dirname(f)); tier = "_".join(s.split("_")[:-1])
        gtf = f"data/patches/{tier}/{s}/graphs/core_observed.graph.json"
        if not os.path.exists(gtf):
            continue
        g = json.loads(open(gtf).read()); cmp = json.loads(open(f).read())
        gt_polys = [np.asarray(e["polyline"], float) for e in g["edges"] if e.get("polyline")]
        if not gt_polys:
            continue
        gt_nodes = np.array([n["pos"] for n in g["nodes"]], float) if g["nodes"] else np.zeros((0, 3))
        pe = cmp.get("pred_edges", []); fpe = cmp.get("false_pred_edges", [])
        pn = cmp.get("pred_nodes", [])

        # tau comes from nearest-neighbour spacing of predicted nodes
        if len(pn) >= 2:
            pxyz = np.array([p["coord"] for p in pn], float)
            dd, _ = cKDTree(pxyz).query(pxyz, k=2)
            pred_nn += dd[:, 1].tolist()
        for e in pe:
            pl = np.asarray(e["polyline"], float)
            if len(pl) >= 2:
                pred_len.append(float(np.sum(np.linalg.norm(np.diff(pl, axis=0), axis=1))))

        # library of false predicted edges, split into short clutter and long fragments
        n_short = 0
        n_long = 0
        for i in fpe:
            if i >= len(pe):
                continue
            pl = np.asarray(pe[i]["polyline"], float)
            if len(pl) < 2:
                continue
            mid = pl.mean(0)
            d0, tang = _nearest_pipe_frame(mid, gt_polys)
            direction = pl[-1] - pl[0]; dn = np.linalg.norm(direction)
            rel = float(np.arccos(np.clip(abs(np.dot(direction / (dn + 1e-9), tang)), 0, 1)))  # 0 = parallel
            length = float(dn)
            radius = float(np.mean(pe[i].get("radius_profile") or [0.01]))
            attached = 0.0
            if len(gt_nodes):
                de = min(np.min(np.linalg.norm(gt_nodes - pl[0], axis=1)),
                         np.min(np.linalg.norm(gt_nodes - pl[-1], axis=1)))
                attached = 1.0 if de < 0.03 else 0.0
            if length <= 0.03:
                lib.append([d0, length, radius, rel, attached]); n_short += 1
            elif length <= 0.30:
                # dz: depth offset from the nearest GT pipe (ghost echoes are usually deeper, dz > 0)
                dz = 0.0
                if gt_polys:
                    best = (1e9, 0.0)
                    for q in gt_polys:
                        if not len(q):
                            continue
                        dd = np.linalg.norm(q - mid, axis=1); jj = int(dd.argmin())
                        if dd[jj] < best[0]:
                            best = (float(dd[jj]), float(q[jj, 0]))
                    dz = float(mid[0] - best[1])
                lib_long.append([d0, length, radius, rel, attached, dz]); n_long += 1

        # patch features for the count models: mean occlusion, edge count, mean depth
        occs, deps = [], []
        for ei, q in enumerate(gt_polys):
            gp = _resample(q, N_PTS)
            occs.append(_occlusion_of_points(gp, gt_polys, ei)); deps.append(float(gp[:, 0].mean()))
        patchX.append([float(np.mean(occs)) if occs else 0.0, float(len(gt_polys)),
                       float(np.mean(deps)) if deps else 0.1])
        patch_cnt.append(n_short)
        patch_cnt_long.append(n_long)

        # node-miss labels: GT nodes the Patch Reconstructor missed (5 cm tolerance)
        NX = node_features(g, gt_polys)
        missed = set(cmp.get("missed_gt_nodes", []))
        for i in range(NX.shape[0]):
            nodeX.append(NX[i]); node_miss.append(1 if i in missed else 0)

    lib = np.array(lib, np.float32)
    lib_long = np.array(lib_long, np.float32).reshape(-1, 6)
    patchX = np.array(patchX, np.float32); patch_cnt = np.array(patch_cnt, np.float32)
    tau = float(np.percentile(pred_nn, 3)) if pred_nn else 0.02
    min_frag = float(np.percentile(pred_len, 3)) if pred_len else 0.02

    # count models: patch features -> expected number of false edges
    from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    cnt_model = HistGradientBoostingRegressor(max_iter=200, max_depth=4, learning_rate=0.05)
    cnt_model.fit(patchX, patch_cnt)
    patch_cnt_long = np.array(patch_cnt_long, np.float32)
    cnt_long_model = HistGradientBoostingRegressor(max_iter=200, max_depth=4, learning_rate=0.05)
    cnt_long_model.fit(patchX, patch_cnt_long)

    # node-miss classifier: node features -> P(missed)
    nodeX = np.array(nodeX, np.float32); node_miss = np.array(node_miss, np.int64)
    Xtr, Xva, ytr, yva = train_test_split(nodeX, node_miss, test_size=0.2, random_state=0)
    miss_model = HistGradientBoostingClassifier(max_iter=300, max_depth=4, learning_rate=0.05,
                                                l2_regularization=1.0, random_state=0)
    miss_model.fit(Xtr, ytr)
    miss_auc = roc_auc_score(yva, miss_model.predict_proba(Xva)[:, 1])

    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "corruption_params.npz"),
                        spurious_lib=lib, spurious_long_lib=lib_long,
                        tau=tau, min_frag=min_frag,
                        lib_cols=np.array(["offset", "length", "radius", "rel_angle", "attached"]),
                        patch_cols=np.array(["occ_mean", "n_edges", "depth_mean"]))
    joblib.dump(cnt_model, os.path.join(args.out, "spurious_count.joblib"))
    joblib.dump(cnt_long_model, os.path.join(args.out, "spurious_long_count.joblib"))
    joblib.dump({"model": miss_model, "feat": NODE_FEAT}, os.path.join(args.out, "node_miss.joblib"))

    nk = np.array(nodeX); ki = {k: NODE_FEAT.index(f"kind_{k}") for k in _NODE_KINDS}
    jm = node_miss[nk[:, ki["JUNCTION"]] > 0.5].mean() if (nk[:, ki["JUNCTION"]] > 0.5).any() else 0
    em = node_miss[nk[:, ki["ENDPOINT"]] > 0.5].mean() if (nk[:, ki["ENDPOINT"]] > 0.5).any() else 0
    oi = NODE_FEAT.index("occlusion")
    om = node_miss[nk[:, oi] >= 0.3].mean() if (nk[:, oi] >= 0.3).any() else 0
    print("== calibrated from data (nothing hand-set) ==")
    print(f"  node-miss: overall={node_miss.mean():.3f} JUNCTION={jm:.3f} ENDPOINT={em:.3f} "
          f"occluded(>=0.3)={om:.3f}  AUC={miss_auc:.3f}")
    print(f"  tau (node-merge tol)   = {tau*1000:.1f}mm  (reconstructor node resolution, 3rd pct)")
    print(f"  min_frag (shortest edge)= {min_frag*1000:.1f}mm  (3rd pct of pred-edge length)")
    print(f"  spurious count: mean={patch_cnt.mean():.2f}/patch  p90={np.percentile(patch_cnt,90):.0f}")
    print(f"  spurious long lib: n={len(lib_long)}  cnt mean={patch_cnt_long.mean():.2f}/patch")
    print(f"  spurious lib: n={len(lib)}  offset med={np.median(lib[:,0])*100:.1f}cm  "
          f"len med={np.median(lib[:,1])*100:.1f}cm  radius med={np.median(lib[:,2])*1000:.1f}mm  "
          f"attached={lib[:,4].mean():.2f}  parallel(rel<30deg)={np.mean(lib[:,3]<0.52):.2f}")
    print(f"  -> {args.out}/corruption_params.npz + spurious_count.joblib")


if __name__ == "__main__":
    main()
