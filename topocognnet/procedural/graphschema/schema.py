"""Canonical STEP-GRAPH/1.0 pipe-graph dataclasses and JSON serialization.

Separate from the Patch Reconstructor scene schema.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import angle_descriptor, curvature_max, outgoing_direction, polyline_length

SCHEMA_VERSION = "step-graph/1.0"
ANGLE_DESCRIPTOR_SIZE = 12


class NodeKind(str, Enum):
    ENDPOINT = "ENDPOINT"
    JUNCTION = "JUNCTION"
    STRUCTURE_PORT = "STRUCTURE_PORT"
    BOUNDARY = "BOUNDARY"


def _vec3(value: Any) -> list[float]:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if len(arr) != 3 or not np.isfinite(arr).all():
        raise ValueError(f"expected finite vec3, got {value}")
    return arr.astype(float).tolist()


def _profile(value: Any, default: float, n: int) -> list[float]:
    vals = [float(v) for v in (value or [])]
    if not vals:
        return [float(default)] * max(n, 1)
    if len(vals) == n:
        return vals
    xp = np.linspace(0.0, 1.0, len(vals))
    x = np.linspace(0.0, 1.0, max(n, 1))
    return np.interp(x, xp, vals).astype(float).tolist()


@dataclass
class CanonicalNode:
    id: int
    pos: list[float]
    node_kind: str
    degree: int = 0
    radius_at_node: float = 0.0
    depth: float | None = None
    incident_dirs: list[list[float]] = field(default_factory=list)
    angle_descriptor: list[float] = field(default_factory=lambda: [0.0] * ANGLE_DESCRIPTOR_SIZE)
    material_at_node: str = "UNK"
    confidence: float = 1.0
    observed: bool = True
    frontier: bool = False
    aux_fork_label: str | None = None

    def __post_init__(self) -> None:
        self.id = int(self.id)
        self.pos = _vec3(self.pos)
        self.node_kind = NodeKind(self.node_kind).value
        self.degree = int(self.degree)
        self.radius_at_node = float(self.radius_at_node)
        self.depth = float(self.pos[0] if self.depth is None else self.depth)
        self.incident_dirs = [_vec3(v) for v in self.incident_dirs]
        desc = [float(v) for v in self.angle_descriptor]
        self.angle_descriptor = (desc + [0.0] * ANGLE_DESCRIPTOR_SIZE)[:ANGLE_DESCRIPTOR_SIZE]
        self.material_at_node = normalize_material(self.material_at_node)
        self.confidence = float(self.confidence)


@dataclass
class CanonicalEdge:
    id: int
    u: int
    v: int
    exists: bool = True
    polyline: list[list[float]] = field(default_factory=list)
    radius_profile: list[float] = field(default_factory=list)
    depth_profile: list[float] = field(default_factory=list)
    material: str = "UNK"
    length: float = 0.0
    curvature_max: float = 0.0
    parallel_group: int = -1
    confidence: float = 1.0
    observed: bool = True
    frontier: bool = False

    def __post_init__(self) -> None:
        self.id, self.u, self.v = int(self.id), int(self.u), int(self.v)
        self.polyline = [_vec3(p) for p in self.polyline]
        n = len(self.polyline)
        self.radius_profile = _profile(self.radius_profile, 0.0, n)
        self.depth_profile = _profile(self.depth_profile, 0.0, n)
        self.material = normalize_material(self.material)
        self.length = float(self.length)
        self.curvature_max = float(self.curvature_max)
        self.parallel_group = int(self.parallel_group)
        self.confidence = float(self.confidence)


@dataclass
class CanonicalGraph:
    graph_id: str
    nodes: list[CanonicalNode] = field(default_factory=list)
    edges: list[CanonicalEdge] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def node_map(self) -> dict[int, CanonicalNode]:
        return {node.id: node for node in self.nodes}

    def edge_map(self) -> dict[tuple[int, int], CanonicalEdge]:
        return {edge_key(e.u, e.v): e for e in self.edges if e.exists}

    def copy(self) -> "CanonicalGraph":
        return graph_from_dict(graph_to_dict(self), validate=False)

    def refresh_geometry(self) -> None:
        nodes = self.node_map()
        incident: dict[int, list[tuple[int, list[float], float, str]]] = {nid: [] for nid in nodes}
        for edge in self.edges:
            if not edge.exists or edge.u not in nodes or edge.v not in nodes:
                continue
            if not edge.polyline:
                edge.polyline = [nodes[edge.u].pos, nodes[edge.v].pos]
            # Orient the stored geometry from u to v.
            p = np.asarray(edge.polyline)
            if np.linalg.norm(p[0] - nodes[edge.u].pos) > np.linalg.norm(p[-1] - nodes[edge.u].pos):
                edge.polyline.reverse()
                edge.radius_profile.reverse()
                edge.depth_profile.reverse()
            edge.length = polyline_length(edge.polyline)
            edge.curvature_max = curvature_max(edge.polyline)
            edge.depth_profile = [float(p[0]) for p in edge.polyline]
            edge.radius_profile = _profile(edge.radius_profile, 0.0, len(edge.polyline))
            incident[edge.u].append((edge.id, outgoing_direction(edge.polyline, True), edge.radius_profile[0], edge.material))
            incident[edge.v].append((edge.id, outgoing_direction(edge.polyline, False), edge.radius_profile[-1], edge.material))
        for node in self.nodes:
            rows = sorted(incident[node.id], key=lambda row: row[0])
            node.degree = len(rows)
            node.incident_dirs = [row[1] for row in rows]
            node.angle_descriptor = angle_descriptor(node.incident_dirs)
            if rows:
                node.radius_at_node = float(np.mean([row[2] for row in rows]))
                materials = [row[3] for row in rows]
                node.material_at_node = max(set(materials), key=materials.count)
            node.depth = float(node.pos[0])

    def validate(self, *, clean: bool = False) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"schema_version={self.schema_version}, expected {SCHEMA_VERSION}")
        node_ids = [n.id for n in self.nodes]
        edge_ids = [e.id for e in self.edges]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("duplicate node ids")
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("duplicate edge ids")
        nodes = self.node_map()
        degree = {nid: 0 for nid in nodes}
        pairs: set[tuple[int, int]] = set()
        for edge in self.edges:
            if not edge.exists:
                continue
            if edge.u == edge.v:
                raise ValueError(f"self-loop edge {edge.id} is not canonical")
            if edge.u not in nodes or edge.v not in nodes:
                raise ValueError(f"edge {edge.id} references missing node")
            pair = edge_key(edge.u, edge.v)
            if pair in pairs:
                raise ValueError(f"duplicate canonical edge pair {pair}; STEP-GRAPH/1.0 is a simple graph")
            pairs.add(pair)
            degree[edge.u] += 1
            degree[edge.v] += 1
            if not (0.0 <= edge.confidence <= 1.0):
                raise ValueError(f"edge {edge.id} confidence outside [0,1]")
            if len(edge.polyline) < 2:
                raise ValueError(f"edge {edge.id} needs at least two polyline points")
            if len(edge.radius_profile) != len(edge.polyline) or len(edge.depth_profile) != len(edge.polyline):
                raise ValueError(f"edge {edge.id} profile lengths must match polyline")
        for node in self.nodes:
            if not (0.0 <= node.confidence <= 1.0):
                raise ValueError(f"node {node.id} confidence outside [0,1]")
            if node.degree != degree[node.id]:
                raise ValueError(f"node {node.id} stores degree {node.degree}, actual {degree[node.id]}")
            if clean and degree[node.id] == 2:
                raise ValueError(f"clean graph has degree-2 topological node {node.id}")
            if clean and len(node.incident_dirs) != node.degree:
                raise ValueError(f"node {node.id} incident_dirs length mismatch")
            if len(node.angle_descriptor) != ANGLE_DESCRIPTOR_SIZE:
                raise ValueError(f"node {node.id} angle descriptor must have {ANGLE_DESCRIPTOR_SIZE} bins")
            if clean and node.node_kind == NodeKind.ENDPOINT.value and node.degree != 1:
                raise ValueError(f"ENDPOINT {node.id} has degree {node.degree}")
            if clean and node.node_kind == NodeKind.JUNCTION.value and node.degree < 3:
                raise ValueError(f"JUNCTION {node.id} has degree {node.degree}")


def edge_key(u: int, v: int) -> tuple[int, int]:
    return (int(u), int(v)) if u < v else (int(v), int(u))


def normalize_material(name: str | None) -> str:
    value = (name or "UNK").strip().upper()
    aliases = {
        "UNKNOWN": "UNK", "PVC_PLASTIC": "PVC", "METAL": "STEEL",
        "AIR_VOID": "AIR", "DRY_SAND": "SAND",
    }
    return aliases.get(value, value)


def graph_to_dict(graph: CanonicalGraph) -> dict[str, Any]:
    return asdict(graph)


def graph_from_dict(data: dict[str, Any], *, validate: bool = True, clean: bool = False) -> CanonicalGraph:
    graph = CanonicalGraph(
        graph_id=str(data.get("graph_id", data.get("map_id", "graph"))),
        nodes=[CanonicalNode(**row) for row in data.get("nodes", [])],
        edges=[CanonicalEdge(**row) for row in data.get("edges", [])],
        metadata=dict(data.get("metadata", {})),
        schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
    )
    if validate:
        graph.validate(clean=clean)
    return graph


def save_graph(graph: CanonicalGraph, path: str | Path, *, clean: bool = False) -> Path:
    graph.validate(clean=clean)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(graph_to_dict(graph), handle, indent=2, allow_nan=False)
    return path


def load_graph(path: str | Path, *, clean: bool = False) -> CanonicalGraph:
    with Path(path).open() as handle:
        return graph_from_dict(json.load(handle), clean=clean)
