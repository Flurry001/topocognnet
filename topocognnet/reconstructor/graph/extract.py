"""Rule-based extraction of a pipe graph (Scene) from the dense Patch Reconstructor outputs.

The gated centerline field is skeletonized; skeleton ends, branch voxels and J peaks become nodes,
the degree-2 chains between them become polylines, and radius and material are sampled along them.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import networkx as nx
import numpy as np
from scipy.ndimage import maximum_filter
from skimage.morphology import skeletonize

from ..data.rasterize import Schema
from ..data.scene_schema import Edge, Graph, Node, Pipe, Scene, Volume


@dataclass
class ExtractConfig:
    pipe_prob_thr:     float = 0.5        # threshold on softmax(S) for the pipe class
    centerline_thr:    float = 0.3        # threshold on L_pred
    junction_thr:      float = 0.4        # threshold for J_pred local maxima
    junction_nms_vox:  int   = 3          # NMS radius in voxels
    min_spur_voxels:   int   = 4          # dangling spurs shorter than this are dropped
    use_pipe_gate:     bool  = True       # L *= P(pipe) before thresholding
    simplify_eps_m:    float = 0.008      # RDP tolerance for edge polylines (meters)
    boundary_margin_vox: int = 2          # ends this close to a patch face become boundary nodes
    # outputs for the Graph Refiner
    conf_temperature:  float = 1.0        # confidence temperature (> 1 is more conservative)
    emit_embeddings:   bool  = True       # pool backbone features onto nodes and edges


def _rdp(points: list, eps: float) -> list:
    """3D Ramer-Douglas-Peucker simplification (eps in meters) that removes voxel staircases."""
    if len(points) < 3:
        return points
    pts = np.asarray(points, dtype=np.float64)
    start, end = pts[0], pts[-1]
    line = end - start
    L = np.linalg.norm(line)
    if L < 1e-12:
        d = np.linalg.norm(pts - start, axis=1)
    else:
        d = np.linalg.norm(np.cross(pts - start, line), axis=1) / L
    idx = int(np.argmax(d))
    if d[idx] > eps:
        left = _rdp(pts[:idx + 1].tolist(), eps)
        right = _rdp(pts[idx:].tolist(), eps)
        return left[:-1] + right
    return [pts[0].tolist(), pts[-1].tolist()]


def _calibrate(p: np.ndarray | float, temperature: float) -> float:
    """Temperature scaling: sigmoid(logit(p) / T); T > 1 pulls confidences toward 0.5."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    if abs(temperature - 1.0) < 1e-6:
        return float(p) if p.ndim == 0 else p
    logit = np.log(p / (1 - p))
    cal = 1.0 / (1.0 + np.exp(-logit / temperature))
    return float(cal) if cal.ndim == 0 else cal


def _neighbors26(p: tuple[int, int, int]) -> Iterable[tuple[int, int, int]]:
    z, y, x = p
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz or dy or dx:
                    yield (z + dz, y + dy, x + dx)


def build_skel_graph(skel: np.ndarray) -> nx.Graph:
    g = nx.Graph()
    voxels = np.argwhere(skel)
    vset = {tuple(p) for p in voxels.tolist()}
    g.add_nodes_from(vset)
    for p in vset:
        for q in _neighbors26(p):
            if q in vset and p < q:
                g.add_edge(p, q)
    return g


def find_endpoints(g: nx.Graph) -> list[tuple[int, int, int]]:
    return [n for n, d in g.degree() if d == 1]


def find_junction_voxels(g: nx.Graph) -> list[tuple[int, int, int]]:
    return [n for n, d in g.degree() if d >= 3]


def junction_peaks_from_J(J_pred: np.ndarray, thr: float, nms: int
                          ) -> list[tuple[int, int, int]]:
    """Local-max NMS on the J heatmap."""
    if J_pred.ndim == 4:
        J_pred = J_pred[0]
    fmax = maximum_filter(J_pred, size=2 * nms + 1)
    peaks = (J_pred == fmax) & (J_pred >= thr)
    return [tuple(p) for p in np.argwhere(peaks).tolist()]


def boundary_skel_voxels(skel: np.ndarray) -> list[tuple[int, int, int]]:
    D, H, W = skel.shape
    out: list[tuple[int, int, int]] = []
    if not skel.any():
        return out
    for v in np.argwhere(skel[0,  :, :]): out.append((0,             int(v[0]), int(v[1])))
    for v in np.argwhere(skel[-1, :, :]): out.append((D - 1,         int(v[0]), int(v[1])))
    for v in np.argwhere(skel[:, 0,  :]): out.append((int(v[0]), 0,            int(v[1])))
    for v in np.argwhere(skel[:, -1, :]): out.append((int(v[0]), H - 1,        int(v[1])))
    for v in np.argwhere(skel[:, :, 0]):  out.append((int(v[0]), int(v[1]),    0))
    for v in np.argwhere(skel[:, :, -1]): out.append((int(v[0]), int(v[1]),    W - 1))
    return list(set(out))


def trace_edges(g: nx.Graph, node_set: set[tuple[int, int, int]]
                ) -> list[list[tuple[int, int, int]]]:
    """Trace polylines from each node through degree-2 voxels to another node or a dead end."""
    polylines: list[list[tuple[int, int, int]]] = []
    seen: set[frozenset[tuple[tuple[int, int, int], tuple[int, int, int]]]] = set()

    def walk_from(start, first_nbr):
        path = [start, first_nbr]
        prev, cur = start, first_nbr
        while True:
            if cur in node_set:
                return path
            nbrs = [n for n in g.neighbors(cur) if n != prev]
            if len(nbrs) != 1:
                # dead end or unrecognized branch: stop here
                return path
            prev, cur = cur, nbrs[0]
            path.append(cur)
            if len(path) > 10000:           # safety limit
                return path

    for n in node_set:
        if n not in g:
            continue
        for nbr in g.neighbors(n):
            poly = walk_from(n, nbr)
            if poly[-1] in node_set and poly[0] != poly[-1]:
                key = frozenset({poly[0], poly[-1]})
                # Deduplicate both directions but keep parallel multi-edges.
                fp = tuple(poly)
                rp = tuple(poly[::-1])
                if fp in seen or rp in seen:
                    continue
                seen.add(fp); seen.add(rp)
                polylines.append(poly)
            elif poly[-1] not in node_set:
                # dangling spur: kept here, short ones are pruned by the caller
                polylines.append(poly)
    return polylines


def _sample_along(field: np.ndarray, polyline: list[tuple[int, int, int]]
                  ) -> np.ndarray:
    """Nearest-voxel lookup of field[..., z, y, x] along a polyline."""
    if field.ndim == 4:                # [C, D, H, W]
        idx = np.array(polyline, dtype=np.int64)
        return field[:, idx[:, 0], idx[:, 1], idx[:, 2]]
    idx = np.array(polyline, dtype=np.int64)
    return field[idx[:, 0], idx[:, 1], idx[:, 2]]


def extract_graph(
    S_pred: np.ndarray, L_pred: np.ndarray,
    R_pred: np.ndarray | None, T_pred: np.ndarray | None,
    J_pred: np.ndarray, Jt_pred: np.ndarray | None,
    M_pred: np.ndarray | None,
    *,
    volume: Volume,
    schema: Schema,
    cfg: ExtractConfig | None = None,
    feat: np.ndarray | None = None,
    E_pred: np.ndarray | None = None,
) -> Scene:
    """Convert predicted dense fields into a Scene (graph plus provisional pipes).

    S_pred [C_sem,D,H,W], Jt_pred [C_node,D,H,W] and M_pred [C_mat,D,H,W] are softmax probabilities;
    L_pred and J_pred [D,H,W] are sigmoid probabilities; R_pred [D,H,W] is the radius in meters;
    T_pred [3,D,H,W] is the unit tangent; feat [Cf,D,H,W] are optional backbone features pooled
    into node and edge embeddings for the Graph Refiner.
    """
    cfg = cfg or ExtractConfig()
    feat = None if feat is None else np.asarray(feat)

    # 1. Threshold and skeletonize.
    if S_pred.ndim == 4:
        p_pipe = S_pred[schema.sem_classes.get("pipe", 1)]
    else:
        p_pipe = (S_pred == schema.sem_classes.get("pipe", 1)).astype(np.float32)

    L = np.asarray(L_pred)
    if cfg.use_pipe_gate:
        L = L * p_pipe
    L_bin = L >= cfg.centerline_thr
    skel = skeletonize(L_bin).astype(bool)

    if not skel.any():
        return Scene(volume=volume, meta={"strategy": "A", "skel_empty": True})

    # 2. Skeleton graph and nodes.
    g = build_skel_graph(skel)
    endpoints = set(find_endpoints(g))
    junctions = set(find_junction_voxels(g))
    # add J heatmap peaks that lie on the skeleton
    for p in junction_peaks_from_J(J_pred, cfg.junction_thr, cfg.junction_nms_vox):
        if p in g:
            junctions.add(p)
    # Ends near a patch face are boundary (frontier) nodes: the generator continues every pipe
    # that reaches a face into the halo, so only interior ends are true endpoints. The margin
    # allows for the predicted centerline fading slightly before the face.
    Dz, Hy, Wx = skel.shape
    mg = cfg.boundary_margin_vox

    def _near_face(v):
        z, y, x = v
        return (z <= mg or z >= Dz - 1 - mg or y <= mg or y >= Hy - 1 - mg
                or x <= mg or x >= Wx - 1 - mg)

    node_voxels: set[tuple[int, int, int]] = endpoints | junctions

    if not node_voxels:
        # closed loop without nodes: use any skeleton voxel as the node
        node_voxels.add(next(iter(g.nodes)))

    # 3. Trace polylines and drop short spurs.
    polylines = trace_edges(g, node_voxels)
    polylines = [
        poly for poly in polylines
        if not (poly[-1] not in node_voxels and len(poly) < cfg.min_spur_voxels)
    ]

    # 4. Build the Scene.
    spacing = np.asarray(volume.spacing)
    origin  = np.asarray(volume.origin)

    def vox_to_world(p):
        return (np.asarray(p, dtype=np.float64) * spacing + origin).tolist()

    nodes: list[Node] = []
    nid_of: dict[tuple[int, int, int], int] = {}
    for vox in sorted(node_voxels):
        if vox not in g:
            continue
        deg = g.degree[vox]
        if deg >= 3:
            ntype = "branch"                      # real junction, wherever it is
        elif _near_face(vox):
            ntype = "boundary"                    # end at a patch face = frontier
        elif deg == 1:
            ntype = "endpoint"                    # interior end
        else:
            ntype = "endpoint"
        # Jt may refine the type but never overrides the topology-derived endpoint/branch.
        if Jt_pred is not None and Jt_pred.ndim == 4:
            probs = Jt_pred[:, vox[0], vox[1], vox[2]]
            type_id = int(np.argmax(probs))
            inv = {v: k for k, v in schema.node_types.items()}
            cand = inv.get(type_id)
            # only endpoint -> structure_port; boundary depends on the face test alone
            if cand == "structure_port" and deg >= 1 and ntype != "boundary":
                ntype = "structure_port"
        attrs: dict = {"confidence": _calibrate(float(J_pred[vox]),
                                                cfg.conf_temperature),
                       "frontier": (ntype == "boundary")}
        if R_pred is not None:
            attrs["radius"] = float(R_pred[vox])
        attrs["depth"] = float(vox_to_world(vox)[0])
        if cfg.emit_embeddings and feat is not None:
            # pooled backbone features as appearance evidence for the Graph Refiner
            attrs["embedding"] = feat[:, vox[0], vox[1], vox[2]].astype(
                np.float32).tolist()
        nid_of[vox] = len(nodes)
        nodes.append(Node(id=len(nodes), coord=tuple(vox_to_world(vox)),
                          type=ntype, attrs=attrs))

    pipes: list[Pipe] = []
    edges: list[Edge] = []
    inv_mat = {v: k for k, v in schema.material_classes.items()}

    for poly in polylines:
        if poly[0] not in nid_of or poly[-1] not in nid_of:
            continue
        u_id = nid_of[poly[0]]
        v_id = nid_of[poly[-1]]
        # world-space polyline, RDP-simplified to remove voxel staircases
        world_poly = [vox_to_world(p) for p in poly]
        if cfg.simplify_eps_m > 0:
            world_poly = _rdp(world_poly, cfg.simplify_eps_m)
        if R_pred is not None:
            r_prof = [float(R_pred[p]) for p in poly]
            radius = float(np.median(r_prof)) if r_prof else 0.005
        else:
            r_prof = [0.005] * len(poly)
            radius = 0.005
        radius = max(radius, 1e-3)
        # majority material along the polyline
        if M_pred is not None and M_pred.ndim == 4:
            mat_ids = [int(np.argmax(M_pred[:, p[0], p[1], p[2]])) for p in poly]
            from collections import Counter
            mat_name = inv_mat[Counter(mat_ids).most_common(1)[0][0]]
        else:
            mat_name = "unknown"
        # edge confidence = calibrated mean of L along the polyline
        l_along = [float(L_pred[p]) for p in poly]
        edge_conf = _calibrate(float(np.mean(l_along)) if l_along else 0.0,
                               cfg.conf_temperature)
        edge_emb = None
        if cfg.emit_embeddings and feat is not None:
            samp = _sample_along(feat, poly)            # [Cf, M]
            edge_emb = samp.mean(axis=1).astype(np.float32).tolist()

        # arc length (meters)
        wp = np.asarray(world_poly)
        seg = np.linalg.norm(np.diff(wp, axis=0), axis=1)
        length = float(seg.sum())

        pipe_id = len(pipes)
        pipes.append(Pipe(id=pipe_id, centerline=world_poly, radius=radius,
                          material=mat_name,
                          endpoints_type=(nodes[u_id].type, nodes[v_id].type)))
        eid = len(edges)
        edges.append(Edge(id=eid, u=u_id, v=v_id, pipe_ids=[pipe_id],
                          attrs={
                              "polyline":       world_poly,
                              "radius_profile": r_prof,
                              "depth_profile":  [wp[k, 0] for k in range(len(wp))],
                              "material":       mat_name,
                              "length":         length,
                              "curvature_max":  0.0,         # not computed here
                              "parallel_group": None,
                              "confidence":     edge_conf,
                              **({"embedding": edge_emb} if edge_emb is not None
                                 else {}),
                          }))

    scene = Scene(
        volume=volume, pipes=pipes,
        graph=Graph(nodes=nodes, edges=edges),
        meta={
            "strategy": "A",
            "skel_voxels":   int(skel.sum()),
            "n_endpoints":   len(endpoints),
            "n_junctions":   len(junctions),
            "n_boundary":    sum(1 for n in nodes if n.type == "boundary"),
            "n_polylines":   len(polylines),
            "config":        cfg.__dict__,
        },
    )
    # 5. Use strand embeddings to split false crossings.
    if E_pred is not None:
        from .strands import (attach_strand_ids, cluster_strands,
                              resolve_crossings_by_strand)
        strand_labels = cluster_strands(np.asarray(E_pred), L_bin)
        attach_strand_ids(scene, strand_labels, volume)
        n_res = resolve_crossings_by_strand(scene)
        scene.meta["crossings_resolved"] = int(n_res)
        scene.meta["n_strands"] = int(strand_labels.max() + 1)

    # soft check: leftover degree-2 nodes are recorded as a warning, not raised
    try:
        scene.validate()
    except ValueError as exc:
        scene.meta["validate_warning"] = str(exc)
    return scene
