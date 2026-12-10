"""Crop a core+halo scene graph to the supervised core volume.

Edge centerlines are clipped to the core box and BOUNDARY nodes are placed at the crossing points.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from topocognnet.procedural.graphschema.schema import CanonicalEdge, CanonicalGraph, CanonicalNode, NodeKind

from .topology import GenConfig


@dataclass(frozen=True)
class CropResult:
    graph: CanonicalGraph
    core_lo: tuple[float, float, float]
    core_hi: tuple[float, float, float]
    source_graph_id: str


def crop_graph_to_core(graph: CanonicalGraph, cfg: GenConfig, *, graph_id: str | None = None) -> CropResult:
    """Clip a canonical graph to ``cfg``'s core bounding box."""
    lo, hi = cfg.core_bounds
    source_nodes = graph.node_map()
    node_pos = {node.id: np.asarray(node.pos, dtype=np.float64) for node in graph.nodes}
    node_inside = {nid: inside_box(pos, lo, hi) for nid, pos in node_pos.items()}

    out_nodes: list[CanonicalNode] = []
    source_to_out: dict[int, int] = {}
    boundary_to_out: dict[tuple[float, float, float], int] = {}
    out_edges: list[CanonicalEdge] = []

    def add_source_node(source_id: int) -> int:
        if source_id in source_to_out:
            return source_to_out[source_id]
        src = source_nodes[source_id]
        new_id = len(out_nodes)
        kind = src.node_kind
        # A node lying exactly on the crop face is a frontier, not a physical pipe end.
        if on_box_face(np.asarray(src.pos, dtype=np.float64), lo, hi):
            kind = NodeKind.BOUNDARY.value
        out_nodes.append(CanonicalNode(
            id=new_id,
            pos=src.pos,
            node_kind=kind,
            radius_at_node=src.radius_at_node,
            material_at_node=src.material_at_node,
            confidence=src.confidence,
            observed=True,
            frontier=kind == NodeKind.BOUNDARY.value or src.frontier,
            aux_fork_label="TEMP_BOUNDARY" if kind == NodeKind.BOUNDARY.value else src.aux_fork_label,
        ))
        source_to_out[source_id] = new_id
        return new_id

    def add_boundary_node(pos: np.ndarray, radius: float, material: str) -> int:
        key = quantized_key(pos)
        if key in boundary_to_out:
            return boundary_to_out[key]
        new_id = len(out_nodes)
        out_nodes.append(CanonicalNode(
            id=new_id,
            pos=np.asarray(pos, dtype=np.float64).tolist(),
            node_kind=NodeKind.BOUNDARY.value,
            radius_at_node=float(radius),
            material_at_node=material,
            observed=True,
            frontier=True,
            aux_fork_label="TEMP_BOUNDARY",
        ))
        boundary_to_out[key] = new_id
        return new_id

    for edge in graph.edges:
        if not edge.exists or len(edge.polyline) < 2:
            continue
        chunks = clip_polyline(np.asarray(edge.polyline, dtype=np.float64), lo, hi)
        for chunk in chunks:
            if len(chunk.points) < 2:
                continue
            start_pos = chunk.points[0]
            end_pos = chunk.points[-1]
            start_radius = interpolate_profile(edge.radius_profile, chunk.start_t)
            end_radius = interpolate_profile(edge.radius_profile, chunk.end_t)
            if chunk.start_is_original and node_inside.get(edge.u, False):
                u = add_source_node(edge.u)
            else:
                u = add_boundary_node(start_pos, start_radius, edge.material)
            if chunk.end_is_original and node_inside.get(edge.v, False):
                v = add_source_node(edge.v)
            else:
                v = add_boundary_node(end_pos, end_radius, edge.material)
            if u == v:
                continue
            radius_profile = [
                interpolate_profile(edge.radius_profile, t)
                for t in np.linspace(chunk.start_t, chunk.end_t, len(chunk.points))
            ]
            out_edges.append(CanonicalEdge(
                id=len(out_edges),
                u=u,
                v=v,
                polyline=[p.tolist() for p in chunk.points],
                radius_profile=radius_profile,
                depth_profile=[float(p[0]) for p in chunk.points],
                material=edge.material,
                parallel_group=edge.parallel_group,
                confidence=edge.confidence,
                observed=True,
                frontier=out_nodes[u].frontier or out_nodes[v].frontier,
            ))

    # A pipe that leaves and re-enters the core can give two chunks with the same
    # (u, v); multi-edges are not allowed, so keep the longest.
    from topocognnet.procedural.graphschema.schema import edge_key
    by_pair: dict[tuple[int, int], CanonicalEdge] = {}
    for ed in out_edges:
        if ed.u == ed.v:
            continue
        k = edge_key(ed.u, ed.v)
        keep = by_pair.get(k)
        if keep is None or len(ed.polyline) > len(keep.polyline):
            by_pair[k] = ed
    out_edges = list(by_pair.values())
    for i, ed in enumerate(out_edges):
        ed.id = i

    physical_nodes = graph.metadata.get("physical_nodes", [])
    physical_nodes_core = [
        row for row in physical_nodes
        if inside_box(np.asarray(row.get("pos", [np.inf, np.inf, np.inf]), dtype=np.float64), lo, hi)
    ]
    core_graph = CanonicalGraph(
        graph_id=graph_id or f"{graph.graph_id}_core",
        nodes=out_nodes,
        edges=out_edges,
        metadata={
            **graph.metadata,
            "source": "topocognnet.procedural.core_crop",
            "source_graph_id": graph.graph_id,
            "core": {
                "shape": list(cfg.core_shape),
                "spacing": list(cfg.core_spacing),
                "origin": list(cfg.core_origin),
            },
            "crop_core_lo": lo.tolist(),
            "crop_core_hi": hi.tolist(),
            "physical_nodes_core": physical_nodes_core,
            "temporary_node_policy": {
                "BOUNDARY": "temporary frontier placeholder created by crop; not a physical node in the full map",
                "merge_rule": "when a neighbor patch reveals continuation, associate by position/direction and dissolve the boundary placeholder",
            },
        },
    )
    core_graph.refresh_geometry()
    core_graph.validate(clean=False)
    return CropResult(
        graph=core_graph,
        core_lo=tuple(float(v) for v in lo),
        core_hi=tuple(float(v) for v in hi),
        source_graph_id=graph.graph_id,
    )


@dataclass
class PolyChunk:
    points: np.ndarray
    start_t: float
    end_t: float
    start_is_original: bool
    end_is_original: bool


def clip_polyline(polyline: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> list[PolyChunk]:
    """Clip a polyline to an axis-aligned box and keep contiguous chunks."""
    pts = np.asarray(polyline, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        return []
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg_lens.sum())
    if total < 1e-12:
        return []
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    chunks: list[PolyChunk] = []
    current_points: list[np.ndarray] = []
    current_start_t = 0.0
    current_start_original = False
    last_t = 0.0

    for idx, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        clipped = clip_segment_to_box(a, b, lo, hi)
        if clipped is None:
            if current_points:
                chunks.append(PolyChunk(
                    points=dedup_points(current_points),
                    start_t=current_start_t,
                    end_t=last_t,
                    start_is_original=current_start_original,
                    end_is_original=False,
                ))
                current_points = []
            continue
        q0, q1, local_t0, local_t1 = clipped
        global_t0 = (cum[idx] + local_t0 * seg_lens[idx]) / total
        global_t1 = (cum[idx] + local_t1 * seg_lens[idx]) / total
        contiguous = current_points and np.linalg.norm(current_points[-1] - q0) < 1e-7
        if not current_points:
            current_start_t = global_t0
            current_start_original = idx == 0 and local_t0 <= 1e-9 and inside_box(a, lo, hi)
            current_points = [q0, q1]
        elif contiguous:
            current_points.append(q1)
        else:
            chunks.append(PolyChunk(
                points=dedup_points(current_points),
                start_t=current_start_t,
                end_t=last_t,
                start_is_original=current_start_original,
                end_is_original=False,
            ))
            current_start_t = global_t0
            current_start_original = idx == 0 and local_t0 <= 1e-9 and inside_box(a, lo, hi)
            current_points = [q0, q1]
        last_t = global_t1

    if current_points:
        chunks.append(PolyChunk(
            points=dedup_points(current_points),
            start_t=current_start_t,
            end_t=last_t,
            start_is_original=current_start_original,
            end_is_original=inside_box(pts[-1], lo, hi) and np.linalg.norm(current_points[-1] - pts[-1]) < 1e-7,
        ))
    return [chunk for chunk in chunks if len(chunk.points) >= 2]


def clip_segment_to_box(
    a: np.ndarray,
    b: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    d = b - a
    t0, t1 = 0.0, 1.0
    for axis in range(3):
        if abs(d[axis]) < 1e-12:
            if a[axis] < lo[axis] or a[axis] > hi[axis]:
                return None
            continue
        inv = 1.0 / d[axis]
        t_near = (lo[axis] - a[axis]) * inv
        t_far = (hi[axis] - a[axis]) * inv
        if t_near > t_far:
            t_near, t_far = t_far, t_near
        t0 = max(t0, float(t_near))
        t1 = min(t1, float(t_far))
        if t0 > t1:
            return None
    q0 = a + t0 * d
    q1 = a + t1 * d
    return q0, q1, t0, t1


def interpolate_profile(profile: list[float], t: float) -> float:
    values = np.asarray(profile if profile else [0.0], dtype=np.float64)
    if len(values) == 1:
        return float(values[0])
    xp = np.linspace(0.0, 1.0, len(values))
    return float(np.interp(float(np.clip(t, 0.0, 1.0)), xp, values))


def inside_box(pos: np.ndarray, lo: np.ndarray, hi: np.ndarray, *, eps: float = 1e-9) -> bool:
    return bool(np.all(pos >= lo - eps) and np.all(pos <= hi + eps))


def on_box_face(pos: np.ndarray, lo: np.ndarray, hi: np.ndarray, *, eps: float = 1e-7) -> bool:
    return inside_box(pos, lo, hi, eps=eps) and bool(np.any(np.isclose(pos, lo, atol=eps) | np.isclose(pos, hi, atol=eps)))


def quantized_key(pos: np.ndarray, scale: float = 1e-6) -> tuple[float, float, float]:
    return tuple((np.rint(np.asarray(pos, dtype=np.float64) / scale) * scale).tolist())


def dedup_points(points: list[np.ndarray]) -> np.ndarray:
    out = [np.asarray(points[0], dtype=np.float64)]
    for point in points[1:]:
        p = np.asarray(point, dtype=np.float64)
        if np.linalg.norm(p - out[-1]) > 1e-8:
            out.append(p)
    return np.stack(out, axis=0)
