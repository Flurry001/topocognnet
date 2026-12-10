"""Run the Patch Reconstructor on held-out patches and write one comparison.json per sample
(matched, missed and false nodes and edges, plus predicted geometry). These observed errors are
what the Corruption Injector is fitted to.

Usage:
    python -m topocognnet.reconstructor.engine.export_comparison \
        --ckpt <ckpt.pt> --splits <splits.json> --out <dir> --t-crop 656
    python -m topocognnet.corruption.align_pred --archive <dir> --out pipe_dev.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import load_ascan
from ..data.rasterize import Schema
from ..data.scene_schema import Volume
from ..graph.extract import ExtractConfig, extract_graph
from ..metrics.nodes_edges import _greedy_match
from ..models.heads import activate
from ..models.multitask_unet import MultiTaskUNet, MultiTaskUNetConfig


def _load_gt_graph(path: Path):
    """Read core_observed.graph.json -> (nodes_xyz [N,3], edges [(u_idx, v_idx)])."""
    g = json.loads(path.read_text())
    id_to_idx = {n["id"]: i for i, n in enumerate(g["nodes"])}
    xyz = np.array([n.get("pos") or n.get("coord") for n in g["nodes"]],
                   dtype=np.float64) if g["nodes"] else np.zeros((0, 3))
    edges = [(id_to_idx[e["u"]], id_to_idx[e["v"]])
             for e in g["edges"] if e["u"] in id_to_idx and e["v"] in id_to_idx]
    return xyz, edges


@torch.no_grad()
def _predict_scene(model, ascan, bpa, V, schema, device):
    x = torch.from_numpy(ascan).unsqueeze(0).float().to(device)
    if getattr(model.cfg, "use_bpa", False) and bpa is not None:
        feat = model.backbone(x, torch.from_numpy(bpa).unsqueeze(0).float().to(device))
    else:
        feat = model.backbone(x)
    a = activate(model.heads(feat))
    gk = lambda k: a[k][0].cpu().numpy() if k in a else None
    return extract_graph(
        gk("S"), a["L"][0, 0].cpu().numpy(),
        a["R"][0, 0].cpu().numpy() if "R" in a else None, gk("T"),
        a["J"][0, 0].cpu().numpy(), gk("Jt"), gk("M"),
        volume=V, schema=schema, cfg=ExtractConfig(),
        feat=feat[0].cpu().numpy(), E_pred=gk("E"))


def _compare(pred_scene, gt_xyz, gt_edges, thr_m):
    """Match the predicted graph to the GT graph and return a comparison dict."""
    pred_xyz = (np.array([n.coord for n in pred_scene.graph.nodes], dtype=np.float64)
                if pred_scene.graph.nodes else np.zeros((0, 3)))
    # Unthresholded distance from each GT node to the nearest predicted node; it separates
    # true misses from detections that are only offset.
    if len(gt_xyz) and len(pred_xyz):
        gt_nn_dist = np.linalg.norm(gt_xyz[:, None, :] - pred_xyz[None, :, :], axis=-1).min(axis=1)
    else:
        gt_nn_dist = np.full(len(gt_xyz), np.inf)
    matches, _ = _greedy_match(pred_xyz, gt_xyz, thr_m)     # [(pi,gj,dist)]
    pi_to_gi = {pi: gj for pi, gj, _ in matches}
    matched_p = {pi for pi, _, _ in matches}
    matched_g = {gj for _, gj, _ in matches}

    # an edge matches when both ends match and the matched GT nodes are connected
    gt_edge_set = {tuple(sorted(e)) for e in gt_edges}
    pred_edge_keys = []
    for e in pred_scene.graph.edges:
        u, v = pi_to_gi.get(e.u), pi_to_gi.get(e.v)
        pred_edge_keys.append(None if u is None or v is None else tuple(sorted([u, v])))
    matched_edges = [k for k in pred_edge_keys if k is not None and k in gt_edge_set]
    false_pred_edges = [i for i, k in enumerate(pred_edge_keys)
                        if k is None or k not in gt_edge_set]
    missed_gt_edges = [e for e in gt_edge_set
                       if e not in set(matched_edges)]

    return {
        "matched_nodes":  [[int(pi), int(gj)] for pi, gj, _ in matches],
        "missed_gt_nodes":  [int(j) for j in range(len(gt_xyz)) if j not in matched_g],
        "false_pred_nodes": [int(i) for i in range(len(pred_xyz)) if i not in matched_p],
        "matched_edges":  [list(k) for k in matched_edges],
        "missed_gt_edges":  [list(e) for e in missed_gt_edges],
        "false_pred_edges": [int(i) for i in false_pred_edges],
        "node_localization_errors": [float(d) for _, _, d in matches],
        "gt_nn_dist": [float(d) for d in gt_nn_dist],
        # predicted geometry, used to align pipes when fitting the Corruption Injector
        "pred_nodes": [{"id": int(i), "coord": [round(float(c), 5) for c in n.coord]}
                       for i, n in enumerate(pred_scene.graph.nodes)],
        "pred_edges": [{"u": int(e.u), "v": int(e.v),
                        "polyline": [[round(float(c), 5) for c in p]
                                     for p in (e.attrs.get("polyline") or [])],
                        "radius_profile": [round(float(r), 5) for r in (e.attrs.get("radius_profile") or [])]}
                       for e in pred_scene.graph.edges],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True,
                   help="the test split is used as held-out data")
    p.add_argument("--schema", type=Path, default=Path("topocognnet/reconstructor/configs/schema.yaml"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="if >0, only run the first N samples")
    p.add_argument("--thr-voxels", type=float, default=2.0)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--t-crop", type=int, default=0,
                   help="time crop used in training (656 for the released models)")
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    schema = Schema.load(args.schema)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = MultiTaskUNet(MultiTaskUNetConfig(**ck["cfg"]["model"])).to(device).eval()
    model.load_state_dict(ck["model"])

    dirs = [Path(d) for d in json.loads(args.splits.read_text())["test"]]
    if args.limit > 0:
        dirs = dirs[:args.limit]
    V = Volume(shape=[48, 64, 64], spacing=[0.005, 0.005, 0.005], origin=[0.0, 0.0, 0.0])
    thr_m = args.thr_voxels * 0.005 * np.sqrt(3.0)
    args.out.mkdir(parents=True, exist_ok=True)

    agg = {"n": 0, "matched_nodes": 0, "missed_gt_nodes": 0, "false_pred_nodes": 0,
           "matched_edges": 0, "missed_gt_edges": 0, "false_pred_edges": 0}
    for d in dirs:
        gtf = d / "graphs" / "core_observed.graph.json"
        if not gtf.exists():
            continue
        gt_xyz, gt_edges = _load_gt_graph(gtf)
        ascan = load_ascan(d / "physics" / "scan.h5", args.t_crop)
        bpa = None
        if getattr(model.cfg, "use_bpa", False):
            bp = d / "dense" / "bpa.npy"
            bpa = np.load(bp).astype(np.float32)[None] if bp.exists() else np.zeros((1, 48, 64, 64), np.float32)
        sc = _predict_scene(model, ascan, bpa, V, schema, device)
        row = _compare(sc, gt_xyz, gt_edges, thr_m)
        (args.out / d.name).mkdir(parents=True, exist_ok=True)
        (args.out / d.name / "comparison.json").write_text(json.dumps(row))
        agg["n"] += 1
        for k in list(agg)[1:]:
            agg[k] += len(row[k])
    nn = max(agg["matched_nodes"] + agg["missed_gt_nodes"], 1)
    ne = max(agg["matched_edges"] + agg["missed_gt_edges"], 1)
    print(f"[export_comparison] {agg['n']} samples -> {args.out}")
    print(f"  node recall={agg['matched_nodes']/nn:.3f}  miss_rate={agg['missed_gt_nodes']/nn:.3f}  "
          f"false_nodes={agg['false_pred_nodes']}")
    print(f"  edge recall={agg['matched_edges']/ne:.3f}  miss_rate={agg['missed_gt_edges']/ne:.3f}  "
          f"false_edges={agg['false_pred_edges']}")


if __name__ == "__main__":
    main()
