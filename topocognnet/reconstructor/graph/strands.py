"""Cluster strand embeddings into instances and use them to undo false crossings.

A branch node whose incident edges belong to two or more strands is a pass-over seen in projection;
its edges are joined pairwise per strand and the node is removed.
"""
from __future__ import annotations

import numpy as np


def cluster_strands(emb: np.ndarray, mask: np.ndarray, *,
                    bandwidth: float = 0.5, min_size: int = 5,
                    max_clusters: int = 64) -> np.ndarray:
    """Cluster emb [d,D,H,W] inside mask [D,H,W]; returns labels [D,H,W] int, -1 = background."""
    D, H, W = mask.shape
    out = np.full((D, H, W), -1, dtype=np.int32)
    idx = np.argwhere(mask)
    if idx.shape[0] == 0:
        return out
    vecs = emb[:, mask].T.astype(np.float64)              # [N, d]
    remaining = np.arange(vecs.shape[0])
    cid = 0
    while remaining.size > 0 and cid < max_clusters:
        center = vecs[remaining[0]].copy()
        members = remaining[:1]
        for _ in range(5):                                # mean-shift lite
            dist = np.linalg.norm(vecs[remaining] - center, axis=1)
            members = remaining[dist < bandwidth]
            if members.size == 0:
                members = remaining[:1]
                break
            center = vecs[members].mean(0)
        if members.size >= min_size:
            for m in members:
                z, y, x = idx[m]
                out[z, y, x] = cid
            cid += 1
        # remove these voxels either way (cluster or too small)
        remaining = np.setdiff1d(remaining, members, assume_unique=False)
    return out


def _majority_label(labels: np.ndarray, voxels) -> int:
    vals = [int(labels[z, y, x]) for (z, y, x) in voxels
            if labels[z, y, x] >= 0]
    if not vals:
        return -1
    u, c = np.unique(vals, return_counts=True)
    return int(u[c.argmax()])


def attach_strand_ids(scene, strand_labels: np.ndarray, volume) -> None:
    """Set each edge's strand_id to the majority strand label along its polyline (in place)."""
    spacing = np.asarray(volume.spacing)
    origin = np.asarray(volume.origin)

    def world_to_vox(p):
        v = (np.asarray(p) - origin) / spacing
        return tuple(int(round(c)) for c in v)

    for e in scene.graph.edges:
        poly = e.attrs.get("polyline", [])
        voxels = [world_to_vox(p) for p in poly]
        voxels = [(z, y, x) for (z, y, x) in voxels
                  if 0 <= z < strand_labels.shape[0]
                  and 0 <= y < strand_labels.shape[1]
                  and 0 <= x < strand_labels.shape[2]]
        e.attrs["strand_id"] = _majority_label(strand_labels, voxels)


def resolve_crossings_by_strand(scene) -> int:
    """Remove false crossing nodes whose incident edges belong to two or more strands.

    Joins edge pairs per strand and returns the number of removed nodes.
    Call attach_strand_ids first.
    """
    g = scene.graph
    # node id -> incident edges
    incident: dict[int, list] = {n.id: [] for n in g.nodes}
    for e in g.edges:
        incident.setdefault(e.u, []).append(e)
        incident.setdefault(e.v, []).append(e)

    node_by_id = {n.id: n for n in g.nodes}
    removed_nodes: set[int] = set()
    removed_edges: set[int] = set()
    new_edges: list = []
    next_eid = (max((e.id for e in g.edges), default=-1) + 1)

    for n in g.nodes:
        edges = [e for e in incident.get(n.id, []) if e.id not in removed_edges]
        if len(edges) < 3:
            continue
        groups: dict[int, list] = {}
        for e in edges:
            groups.setdefault(e.attrs.get("strand_id", -1), []).append(e)
        real_groups = {s: es for s, es in groups.items() if s >= 0}
        if len(real_groups) < 2:
            continue                                      # one strand: real junction, keep
        # join each strand group of exactly two edges through this node
        consumed = 0
        for s, es in real_groups.items():
            if len(es) != 2:
                continue
            a, b = es
            # far ends of a and b
            ua = a.v if a.u == n.id else a.u
            ub = b.v if b.u == n.id else b.u
            poly = list(a.attrs.get("polyline", [])) + list(b.attrs.get("polyline", []))
            merged = type(a)(id=next_eid, u=ua, v=ub,
                             pipe_ids=list(a.pipe_ids) + list(b.pipe_ids),
                             attrs={**a.attrs, "polyline": poly,
                                    "strand_id": s, "crossing_resolved": True})
            next_eid += 1
            new_edges.append(merged)
            removed_edges.add(a.id); removed_edges.add(b.id)
            consumed += 2
        # every incident edge was joined: pure pass-over, remove the node
        if consumed == len(edges):
            removed_nodes.add(n.id)

    g.edges = [e for e in g.edges if e.id not in removed_edges] + new_edges
    g.nodes = [n for n in g.nodes if n.id not in removed_nodes]
    return len(removed_nodes)
