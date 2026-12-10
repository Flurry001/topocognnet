"""Node and edge precision, recall and F1 against ground truth, matched by metric distance.

Nodes are matched one-to-one by greedy nearest distance within a threshold; an edge matches
when both end nodes match the same ground-truth node pair.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.scene_schema import Scene


@dataclass
class NodeEdgeReport:
    node_precision: float
    node_recall:    float
    node_f1:        float
    node_dist_mean: float
    edge_precision: float
    edge_recall:    float
    edge_f1:        float
    matched: dict


def _coords(scene: Scene) -> np.ndarray:
    if not scene.graph.nodes:
        return np.zeros((0, 3), dtype=np.float64)
    return np.array([n.coord for n in scene.graph.nodes], dtype=np.float64)


def _greedy_match(pred_xyz: np.ndarray, gt_xyz: np.ndarray, thr_m: float
                  ) -> tuple[list[tuple[int, int, float]], np.ndarray]:
    """Greedy one-to-one matching by ascending distance within thr_m; returns (matches, D)."""
    if pred_xyz.size == 0 or gt_xyz.size == 0:
        return [], np.zeros((pred_xyz.shape[0], gt_xyz.shape[0]))
    dz = pred_xyz[:, None, 0] - gt_xyz[None, :, 0]
    dy = pred_xyz[:, None, 1] - gt_xyz[None, :, 1]
    dx = pred_xyz[:, None, 2] - gt_xyz[None, :, 2]
    D = np.sqrt(dz ** 2 + dy ** 2 + dx ** 2)
    flat = np.argsort(D, axis=None)
    Np, Ng = D.shape
    used_p = np.zeros(Np, dtype=bool)
    used_g = np.zeros(Ng, dtype=bool)
    matches: list[tuple[int, int, float]] = []
    for k in flat:
        i, j = divmod(int(k), Ng)
        if used_p[i] or used_g[j]:
            continue
        if D[i, j] > thr_m:
            break
        used_p[i] = used_g[j] = True
        matches.append((i, j, float(D[i, j])))
    return matches, D


def node_edge_pr(pred: Scene, gt: Scene, thr_voxels: float = 2.0) -> NodeEdgeReport:
    """Node and edge P/R/F1; thr_voxels is the threshold in ground-truth voxel diagonals."""
    sp = np.asarray(gt.volume.spacing).min()
    thr_m = thr_voxels * float(sp) * np.sqrt(3.0)

    pred_xyz = _coords(pred)
    gt_xyz   = _coords(gt)
    matches, _ = _greedy_match(pred_xyz, gt_xyz, thr_m)
    n_match = len(matches)
    np_ = pred_xyz.shape[0]; ng = gt_xyz.shape[0]
    p_prec = n_match / max(np_, 1)
    p_rec  = n_match / max(ng, 1)
    p_f1   = 2 * p_prec * p_rec / max(p_prec + p_rec, 1e-9)
    dmean = float(np.mean([m[2] for m in matches])) if matches else float("nan")

    # edges are keyed by sorted pairs of matched ground-truth node ids
    pi_to_gi = {pi: gi for pi, gi, _ in matches}
    gi_to_pi = {gi: pi for pi, gi, _ in matches}

    pred_edges = set()
    for e in pred.graph.edges:
        u_gi = pi_to_gi.get(e.u)
        v_gi = pi_to_gi.get(e.v)
        if u_gi is None or v_gi is None:
            continue
        pred_edges.add(tuple(sorted([u_gi, v_gi])))

    gt_edges = set()
    for e in gt.graph.edges:
        gt_edges.add(tuple(sorted([e.u, e.v])))

    tp = len(pred_edges & gt_edges)
    e_prec = tp / max(len(pred_edges), 1)
    e_rec  = tp / max(len(gt_edges), 1)
    e_f1   = 2 * e_prec * e_rec / max(e_prec + e_rec, 1e-9)

    return NodeEdgeReport(
        node_precision=p_prec, node_recall=p_rec, node_f1=p_f1,
        node_dist_mean=dmean,
        edge_precision=e_prec, edge_recall=e_rec, edge_f1=e_f1,
        matched={"pred_to_gt": pi_to_gi,
                 "thr_m": thr_m,
                 "n_pred_nodes": np_, "n_gt_nodes": ng,
                 "n_pred_edges": len(pred_edges), "n_gt_edges": len(gt_edges)},
    )
