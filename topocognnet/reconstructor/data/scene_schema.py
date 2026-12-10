"""Scene data contract shared by ground-truth scenes and extracted predictions, with JSON I/O.

Coordinates are always meters in (z, y, x) order, z = depth (positive down, surface at z=0).
JSON keys: schema_version, volume {origin, spacing, shape}, pipes, structures,
graph {nodes, edges}, meta.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1


def _as_tuple3(x) -> tuple[float, float, float]:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size != 3:
        raise ValueError(f"expected 3 values, got {a.size}: {x}")
    return float(a[0]), float(a[1]), float(a[2])


def _polyline_to_list(p) -> list[list[float]]:
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"polyline must be [N,3], got {arr.shape}")
    return arr.tolist()


@dataclass
class Volume:
    shape:   tuple[int, int, int]       # [D, H, W]   (z, y, x)
    spacing: tuple[float, float, float] # (dz, dy, dx) meters
    origin:  tuple[float, float, float] # (z0, y0, x0) meters

    def __post_init__(self):
        self.shape   = tuple(int(s) for s in self.shape)   # type: ignore
        self.spacing = _as_tuple3(self.spacing)            # type: ignore
        self.origin  = _as_tuple3(self.origin)             # type: ignore
        if len(self.shape) != 3 or any(s <= 0 for s in self.shape):
            raise ValueError(f"bad volume shape: {self.shape}")

    @property
    def D(self) -> int: return self.shape[0]
    @property
    def H(self) -> int: return self.shape[1]
    @property
    def W(self) -> int: return self.shape[2]

    def world_to_voxel(self, pts) -> np.ndarray:
        """[N,3] world (z,y,x) in meters -> [N,3] continuous voxel indices (iz, iy, ix)."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        return (pts - np.array(self.origin)) / np.array(self.spacing)

    def voxel_to_world(self, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.float64).reshape(-1, 3)
        return idx * np.array(self.spacing) + np.array(self.origin)


@dataclass
class Pipe:
    """One pipe: centerline polyline, radius and material.

    Each Pipe is one piece of geometry (one graph edge); endpoints_type gives the node types
    expected at its two ends.
    """
    id: int
    centerline: list[list[float]]              # [N,3] meters (z,y,x)
    radius: float                              # meters
    material: str = "unknown"
    endpoints_type: tuple[str, str] = ("endpoint", "endpoint")

    def __post_init__(self):
        self.centerline = _polyline_to_list(self.centerline)
        self.radius = float(self.radius)
        self.endpoints_type = (str(self.endpoints_type[0]), str(self.endpoints_type[1]))
        if self.radius <= 0:
            raise ValueError(f"pipe {self.id} has non-positive radius {self.radius}")


@dataclass
class Structure:
    id: int
    type: str                                  # e.g. "manhole" / "box" / "machine"
    mask_path: str | None = None               # optional .obj or .npy reference
    aabb: tuple[tuple[float, float, float],
                tuple[float, float, float]] | None = None   # ((z_lo,y_lo,x_lo),(z_hi,y_hi,x_hi))


@dataclass
class Node:
    id: int
    coord: tuple[float, float, float]          # meters (z,y,x)
    type: str                                  # one of node_types in schema.yaml
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.coord = _as_tuple3(self.coord)


@dataclass
class Edge:
    """Graph edge between nodes u and v; pipe_ids lists the contributing pipes."""
    id: int
    u: int                                     # node id
    v: int                                     # node id
    pipe_ids: list[int] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Graph:
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    def node_by_id(self, nid: int) -> Node:
        for n in self.nodes:
            if n.id == nid:
                return n
        raise KeyError(f"no node with id={nid}")


@dataclass
class Scene:
    volume: Volume
    pipes: list[Pipe] = field(default_factory=list)
    structures: list[Structure] = field(default_factory=list)
    graph: Graph = field(default_factory=Graph)
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Raise ValueError on inconsistent ids or node degrees."""
        pipe_ids = {p.id for p in self.pipes}
        node_ids = {n.id for n in self.graph.nodes}

        if len(pipe_ids) != len(self.pipes):
            raise ValueError("duplicate pipe ids")
        if len(node_ids) != len(self.graph.nodes):
            raise ValueError("duplicate node ids")

        for e in self.graph.edges:
            if e.u not in node_ids or e.v not in node_ids:
                raise ValueError(f"edge {e.id} references missing node ({e.u}->{e.v})")
            for pid in e.pipe_ids:
                if pid not in pipe_ids:
                    raise ValueError(f"edge {e.id} references missing pipe {pid}")

        # Bends are polyline vertices, not degree-2 nodes. Endpoints may have no edge.
        deg = {nid: 0 for nid in node_ids}
        for e in self.graph.edges:
            deg[e.u] += 1
            deg[e.v] += 1
        for n in self.graph.nodes:
            d = deg[n.id]
            if n.type == "endpoint" and d not in (0, 1):
                raise ValueError(f"endpoint node {n.id} has degree {d}")
            if n.type == "branch" and d < 3:
                raise ValueError(f"branch node {n.id} has degree {d} (<3)")
            if d == 2:
                raise ValueError(
                    f"node {n.id} has degree 2; bends must be polyline vertices, not nodes"
                )


def scene_to_dict(scene: Scene) -> dict:
    d = asdict(scene)
    d["schema_version"] = SCHEMA_VERSION
    return d


def scene_from_dict(d: dict) -> Scene:
    v = d["volume"]
    volume = Volume(shape=tuple(v["shape"]),
                    spacing=tuple(v["spacing"]),
                    origin=tuple(v["origin"]))
    pipes = [Pipe(**p) for p in d.get("pipes", [])]
    structures = [Structure(**s) for s in d.get("structures", [])]
    g = d.get("graph", {})
    graph = Graph(
        nodes=[Node(**n) for n in g.get("nodes", [])],
        edges=[Edge(**e) for e in g.get("edges", [])],
    )
    return Scene(volume=volume, pipes=pipes, structures=structures,
                 graph=graph, meta=d.get("meta", {}))


def save_scene(scene: Scene, path: str | Path, *, strict: bool = True) -> Path:
    """Write a Scene to JSON; strict=False skips the topology check (for predicted scenes)."""
    if strict:
        scene.validate()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(scene_to_dict(scene), f, indent=2)
    return p


def load_scene(path: str | Path, *, strict: bool = True) -> Scene:
    with open(path) as f:
        d = json.load(f)
    ver = d.get("schema_version", 0)
    if ver != SCHEMA_VERSION:
        # Soft warning so files from other schema versions stay readable.
        print(f"[scene_schema] WARN: file schema_version={ver}, code={SCHEMA_VERSION}")
    s = scene_from_dict(d)
    if strict:
        s.validate()
    return s
