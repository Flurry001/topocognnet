"""Node-first synthetic pipe topology for one patch scene.

Physical nodes (ENDPOINT, BEND, JUNCTION, CROSSING) are sampled first and joined by straight
segments, then degree-2 BEND nodes are folded into edge polylines to give a STEP-GRAPH/1.0 graph.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from topocognnet.procedural.graphschema.schema import CanonicalEdge, CanonicalGraph, CanonicalNode, NodeKind, edge_key

from .geometry import fillet_polyline, sample_depth_profile, sample_radius_profile
from .primitives import EdgeShape, sample_edge_template


def _rot_yx(vec: np.ndarray, theta: float) -> np.ndarray:
    """Rotate a (z, y, x) direction by theta in the y-x (horizontal) plane; z unchanged."""
    z, y, x = float(vec[0]), float(vec[1]), float(vec[2])
    c, s = np.cos(theta), np.sin(theta)
    return np.array([z, c * y - s * x, s * y + c * x])


PHYSICAL_ENDPOINT = "ENDPOINT"
PHYSICAL_BEND = "BEND"
PHYSICAL_JUNCTION = "JUNCTION"
PHYSICAL_CROSSING = "CROSSING"
PHYSICAL_STRUCTURE_PORT = "STRUCTURE_PORT"


@dataclass
class GenConfig:
    """Scene generation configuration loaded from ``configs/scene.yaml``."""

    core_shape: tuple[int, int, int] = (48, 64, 64)
    core_spacing: tuple[float, float, float] = (0.005, 0.005, 0.005)
    core_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    halo_margin_m: float = 0.24

    shallow_z: tuple[float, float] = (0.04, 0.07)
    deep_z: tuple[float, float] = (0.15, 0.20)
    riser_z_range: tuple[float, float] = (0.04, 0.20)
    layer_min_sep: float = 0.07

    r_thin: tuple[float, float] = (0.010, 0.015)
    r_normal: tuple[float, float] = (0.0175, 0.0275)
    r_thick: tuple[float, float] = (0.030, 0.0425)
    r_xthick: tuple[float, float] = (0.045, 0.060)
    thin_prob: float = 0.20
    normal_prob: float = 0.40
    thick_prob: float = 0.25
    xthick_prob: float = 0.15

    material_weights: dict[str, float] = field(default_factory=lambda: {
        "STEEL": 0.40,
        "PVC": 0.40,
        "CONCRETE": 0.20,
    })
    # A branch radius is at most trunk radius times this ratio.
    branch_radius_ratio_max: float = 1.0

    tier: str = "medium"
    n_primitives: tuple[int, int] = (4, 7)
    junction_prob: float = 0.60
    parallel_prob: float = 0.40
    riser_prob: float = 0.20
    crossing_prob: float = 0.25
    multi_branch_prob: float = 0.20
    n_distractors: tuple[int, int] = (1, 3)
    family_weights: dict[str, float] = field(default_factory=lambda: {
        "straight": 0.10, "l_shape": 0.20, "t_junction": 0.25,
        "y_junction": 0.20, "x_cross": 0.15, "multi_hub": 0.10,
    })

    collision_margin: float = 0.015
    min_bend_radius: float = 0.10
    parallel_offset: float = 0.08
    near_miss_offset: float = 0.025
    cross_layer_dz: float = 0.05

    # Close parallel pairs of a thin and a thick pipe. Off by default, so default
    # generation draws the same random numbers as before.
    pair_force_seed: bool = False        # place pair_n pairs at the start of grow()
    pair_n: tuple[int, int] = (1, 2)     # pairs per sample, inclusive
    pair_thin_r: tuple[float, float] = (0.010, 0.020)    # thin pipe radius, m
    pair_thick_r: tuple[float, float] = (0.025, 0.045)   # thick pipe radius, m
    pair_ratio: tuple[float, float] = (1.5, 3.0)         # thick / thin radius ratio
    pair_center_dist: tuple[float, float] = (0.040, 0.100)  # center distance, m
    pair_dist_skew: float = 1.0          # dist = lo + (hi - lo) * u**skew; >1 favors close pairs
    pair_clearance: float = 0.010        # minimum surface-to-surface gap, m
    pair_angle_deg: float = 8.0          # max angle between the two pipes
    pair_diag_prob: float = 0.25         # P(pair runs at a random in-plane angle)
    pair_worstcase_prob: float = 0.35    # P(thin = PVC/CONCRETE and thick = STEEL)

    # Geometry diversity. All 0 by default (axis-aligned, flat pipes).
    free_orientation_prob: float = 0.0   # P(L/T/X junction gets a random yx-plane rotation)
    branch_angle_jitter_deg: float = 0.0  # branch direction jitter (0 = perpendicular)
    depth_slope_prob: float = 0.0        # P(a straight pipe gets a localized depth step)
    inplane_diag_prob: float = 0.0       # P(a straight pipe is an in-plane diagonal, constant depth)

    @classmethod
    def from_yaml(cls, path: str | Path, tier: str = "medium") -> "GenConfig":
        with Path(path).open() as handle:
            data = yaml.safe_load(handle)
        tier_data = data["difficulty_tiers"][tier]
        n_distractors = tier_data.get("n_distractors", 0)
        if isinstance(n_distractors, int):
            n_distractors = (n_distractors, n_distractors)
        return cls(
            core_shape=tuple(data["core"]["shape"]),
            core_spacing=tuple(data["core"]["spacing"]),
            core_origin=tuple(data["core"]["origin"]),
            halo_margin_m=float(data["halo"]["margin_m"]),
            shallow_z=tuple(data["depth_layers"]["shallow"]),
            deep_z=tuple(data["depth_layers"]["deep"]),
            riser_z_range=tuple(data["depth_layers"]["riser_z_range"]),
            layer_min_sep=float(data["depth_layers"]["layer_min_separation_m"]),
            r_thin=tuple(data["radius"]["thin"]),
            r_normal=tuple(data["radius"]["normal"]),
            r_thick=tuple(data["radius"]["thick"]),
            r_xthick=tuple(data["radius"].get("xthick", [0.090, 0.120])),
            thin_prob=float(data["radius"]["thin_prob"]),
            normal_prob=float(data["radius"].get("normal_prob", 0.40)),
            thick_prob=float(data["radius"]["thick_prob"]),
            xthick_prob=float(data["radius"].get("xthick_prob", 0.15)),
            material_weights=dict(data["materials"]["weights"]),
            branch_radius_ratio_max=float(data.get("branch_radius_ratio_max", 1.0)),
            tier=tier,
            n_primitives=tuple(tier_data["n_primitives"]),
            junction_prob=float(tier_data["junction_prob"]),
            parallel_prob=float(tier_data["parallel_prob"]),
            riser_prob=float(tier_data["riser_prob"]),
            crossing_prob=float(tier_data["crossing_prob"]),
            multi_branch_prob=float(tier_data.get("multi_branch_prob", 0.0)),
            n_distractors=tuple(n_distractors),
            family_weights=dict(tier_data.get("family_weights", {
                "straight": 0.10, "l_shape": 0.20, "t_junction": 0.25,
                "y_junction": 0.20, "x_cross": 0.15, "multi_hub": 0.10,
            })),
            collision_margin=float(data["constraints"]["collision_margin_m"]),
            min_bend_radius=float(data["constraints"]["min_bend_radius_m"]),
            parallel_offset=float(data["constraints"]["parallel_offset_m"]),
            near_miss_offset=float(data["constraints"]["near_miss_offset_m"]),
            cross_layer_dz=float(data["constraints"]["cross_layer_dz_min_m"]),
        )

    @property
    def core_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.asarray(self.core_origin, dtype=np.float64)
        hi = lo + np.asarray(self.core_shape, dtype=np.float64) * np.asarray(self.core_spacing)
        return lo, hi

    @property
    def full_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.core_bounds
        halo = np.array([0.0, self.halo_margin_m, self.halo_margin_m], dtype=np.float64)
        return lo - halo, hi + halo


@dataclass
class NodeDraft:
    id: int
    pos: np.ndarray
    physical_kind: str
    permanent: bool = True
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class EdgeDraft:
    id: int
    u: int
    v: int
    radius: float
    material: str
    shape: EdgeShape = EdgeShape.STRAIGHT
    parallel_group: int = -1
    attrs: dict[str, Any] = field(default_factory=dict)


class TopologyGenerator:
    """Sample physical nodes first, then connect them into pipe centerlines."""

    def __init__(self, cfg: GenConfig):
        self.cfg = cfg
        self.full_lo, self.full_hi = cfg.full_bounds
        self.core_lo, self.core_hi = cfg.core_bounds

    @staticmethod
    def _seg_seg_distance(p0: np.ndarray, p1: np.ndarray,
                          q0: np.ndarray, q1: np.ndarray) -> float:
        """Minimum distance between two 3D segments, in meters."""
        u = p1 - p0; v = q1 - q0; w0 = p0 - q0
        a = float(np.dot(u, u)); b = float(np.dot(u, v)); c = float(np.dot(v, v))
        d = float(np.dot(u, w0)); e = float(np.dot(v, w0))
        denom = a * c - b * b
        if denom < 1e-12:
            s, t = 0.0, e / max(c, 1e-12)
        else:
            s = (b * e - c * d) / denom
            t = (a * e - b * d) / denom
        s = float(np.clip(s, 0.0, 1.0)); t = float(np.clip(t, 0.0, 1.0))
        return float(np.linalg.norm((p0 + s * u) - (q0 + t * v)))

    def _pipe_collides(self, new_a: np.ndarray, new_b: np.ndarray, new_r: float,
                       nodes: list[NodeDraft], edges: list[EdgeDraft],
                       *, allow_share: set[int] | None = None) -> bool:
        """True if a candidate pipe hits an existing edge. Edges touching a node in
        `allow_share` are skipped, since they meet the candidate at a junction."""
        margin = self.cfg.collision_margin
        allow_share = allow_share or set()
        for e in edges:
            if e.u in allow_share or e.v in allow_share:
                continue
            other_r = float(e.radius)
            poly = [nodes[e.u].pos, nodes[e.v].pos]
            for k in range(len(poly) - 1):
                d = self._seg_seg_distance(new_a, new_b,
                                            np.asarray(poly[k]),
                                            np.asarray(poly[k + 1]))
                if d < (new_r + other_r + margin):
                    return True
        return False

    def _multi_branch_collides(self, hub: np.ndarray, branches: list[tuple[np.ndarray, float]],
                                nodes: list[NodeDraft], edges: list[EdgeDraft],
                                allow_share: set[int]) -> bool:
        """Collision check for all branches leaving one hub, including branch-branch hits."""
        for (end, r) in branches:
            if self._pipe_collides(hub, end, r, nodes, edges, allow_share=allow_share):
                return True
        margin = self.cfg.collision_margin
        # Trim 5% at the hub so branches that share the hub do not count as touching.
        for i in range(len(branches)):
            for j in range(i + 1, len(branches)):
                a_end, ra = branches[i]; b_end, rb = branches[j]
                trim_a = hub + 0.05 * (a_end - hub)
                trim_b = hub + 0.05 * (b_end - hub)
                d = self._seg_seg_distance(trim_a, a_end, trim_b, b_end)
                if d < (ra + rb + margin):
                    return True
        return False

    def _canonical_collision_check(self, graph) -> list[tuple[int, int, float]]:
        """Return (edge_i, edge_j, min_distance) for non-adjacent edge pairs that overlap."""
        from topocognnet.procedural.graphschema.schema import edge_key
        ed = list(graph.edges)
        out: list[tuple[int, int, float]] = []
        for i in range(len(ed)):
            for j in range(i + 1, len(ed)):
                ei, ej = ed[i], ed[j]
                if {ei.u, ei.v} & {ej.u, ej.v}:
                    continue
                ri = float(np.mean(ei.radius_profile)) if ei.radius_profile else 0.02
                rj = float(np.mean(ej.radius_profile)) if ej.radius_profile else 0.02
                pi = np.asarray(ei.polyline, dtype=np.float64)
                pj = np.asarray(ej.polyline, dtype=np.float64)
                min_d = float("inf")
                for k in range(len(pi) - 1):
                    for l in range(len(pj) - 1):
                        d = self._seg_seg_distance(pi[k], pi[k + 1], pj[l], pj[l + 1])
                        if d < min_d:
                            min_d = d
                threshold = ri + rj + self.cfg.collision_margin * 0.5
                if min_d < threshold:
                    out.append((ei.id, ej.id, float(min_d)))
        return out

    def grow(self, rng: np.random.Generator | int = 0) -> tuple[list[NodeDraft], list[EdgeDraft], dict[str, Any]]:
        if isinstance(rng, int):
            rng = np.random.default_rng(rng)
        nodes: list[NodeDraft] = []
        edges: list[EdgeDraft] = []
        meta: dict[str, Any] = {
            "tier": self.cfg.tier,
            "generator": "physical_node_first_v2",
            "operations": [],
            "node_semantics": {
                "permanent_true_nodes": [PHYSICAL_ENDPOINT, PHYSICAL_BEND, PHYSICAL_JUNCTION, PHYSICAL_CROSSING],
                "temporary_nodes": ["BOUNDARY nodes are introduced only by core_crop.py"],
            },
        }

        # Pairs go first so later primitives are rejected by collision checks, not the pair.
        if self.cfg.pair_force_seed:
            n_pair = int(rng.integers(self.cfg.pair_n[0], self.cfg.pair_n[1] + 1))
            for _ in range(n_pair):
                if self._add_parallel_pair(rng, nodes, edges):
                    meta["operations"].append({"op": "seed_parallel_pair"})

        n_seeds = int(rng.choice([1, 2, 2, 3], p=[0.3, 0.4, 0.2, 0.1]))
        for seed_i in range(n_seeds):
            family = self._pick_family(rng)
            handler = getattr(self, f"_add_{family}", None)
            if handler is None:
                continue
            handler(rng, nodes, edges)
            meta["operations"].append({"op": f"seed_{family}"})

        n_steps = int(rng.integers(self.cfg.n_primitives[0], self.cfg.n_primitives[1] + 1))
        for step in range(n_steps):
            ops: list[str] = []
            if rng.random() < self.cfg.multi_branch_prob:
                if self._add_multi_hub(rng, nodes, edges):
                    ops.append("multi_hub")
            if rng.random() < self.cfg.junction_prob and edges:
                if self._add_branch_by_splitting_segment(rng, nodes, edges):
                    ops.append("branch_from_sampled_node")
            if rng.random() < self.cfg.parallel_prob and edges:
                if self._add_parallel_run(rng, nodes, edges):
                    ops.append("parallel_run")
            if rng.random() < self.cfg.riser_prob:
                if self._add_riser(rng, nodes, edges):
                    ops.append("riser")
            if rng.random() < self.cfg.crossing_prob:
                if self._add_false_crossing(rng, nodes, edges):
                    ops.append("false_crossing")
            # Occasionally add a new independent component.
            if rng.random() < 0.18 and step < n_steps - 1:
                fam = self._pick_family(rng)
                handler = getattr(self, f"_add_{fam}", None)
                if handler is not None and handler(rng, nodes, edges):
                    ops.append(f"extra_{fam}")
            meta["operations"].append({"step": step, "ops": ops})
        return nodes, edges, meta

    def _pick_family(self, rng: np.random.Generator) -> str:
        """Pick a seed family by cfg.family_weights."""
        names = list(self.cfg.family_weights.keys())
        weights = np.asarray([self.cfg.family_weights[n] for n in names],
                              dtype=np.float64)
        if weights.sum() < 1e-9:
            return "straight"
        weights = weights / weights.sum()
        return str(rng.choice(names, p=weights))

    def make_graph(self, rng: np.random.Generator | int = 0, *, graph_id: str = "synthetic") -> CanonicalGraph:
        if isinstance(rng, int):
            rng = np.random.default_rng(rng)
        # Some seeds give an empty scene; retry, then fall back to one straight pipe.
        nodes, edges, meta = self.grow(rng)
        for _ in range(6):
            if edges:
                break
            nodes, edges, meta = self.grow(rng)
        if not edges:
            self._add_straight(rng, nodes, edges)
        g = drafts_to_graph(nodes, edges, cfg=self.cfg, graph_id=graph_id, metadata=meta)
        # Remove rare collisions missed during growth: drop one edge per colliding pair.
        total_pruned = 0
        for _ in range(5):
            collisions = self._canonical_collision_check(g)
            if not collisions:
                break
            to_drop: set[int] = set()
            edge_lens = {e.id: len(e.polyline) for e in g.edges}
            for (i, j, _) in collisions:
                if i in to_drop or j in to_drop:
                    continue
                drop = i if edge_lens.get(i, 0) <= edge_lens.get(j, 0) else j
                to_drop.add(drop)
            if not to_drop:
                break
            g.edges = [e for e in g.edges if e.id not in to_drop]
            used_ids = {e.u for e in g.edges} | {e.v for e in g.edges}
            g.nodes = [n for n in g.nodes if n.id in used_ids]
            renumber_graph(g)
            g.refresh_geometry()
            g = collapse_degree2_nodes(g)
            for n in g.nodes:
                if n.degree == 1 and n.node_kind == NodeKind.JUNCTION.value:
                    n.node_kind = NodeKind.ENDPOINT.value
            g.refresh_geometry()
            total_pruned += len(to_drop)
        if total_pruned:
            g.metadata = dict(g.metadata or {})
            g.metadata["collisions_pruned"] = total_pruned
        # Round interior corners with Bezier fillets (endpoints kept). The point
        # count changes, so radius and depth profiles are resampled.
        for ed in g.edges:
            poly = np.asarray(ed.polyline, dtype=np.float64)
            if len(poly) < 3:
                continue
            r_first = float(ed.radius_profile[0]) if ed.radius_profile else 0.0
            r_last = float(ed.radius_profile[-1]) if ed.radius_profile else r_first
            smoothed = fillet_polyline(poly, fillet_radius_m=0.035)
            ed.polyline = [p.tolist() for p in smoothed]
            ed.radius_profile = sample_radius_profile(smoothed, r_first, r_last)
            ed.depth_profile = sample_depth_profile(smoothed)
        g.refresh_geometry()
        return g

    def _add_straight(self, rng: np.random.Generator, nodes: list[NodeDraft], edges: list[EdgeDraft]) -> bool:
        for _ in range(8):
            z = self._sample_depth(rng)
            if rng.random() < self.cfg.inplane_diag_prob:
                a, b = self._sample_diagonal_pair(rng, z=z)
            else:
                a, b = self._sample_horizontal_pair(rng, z=z, through_core=True)
            radius, material = self._sample_radius(rng), self._sample_material(rng)
            if self._pipe_collides(a, b, radius, nodes, edges):
                continue
            if rng.random() < self.cfg.depth_slope_prob:
                # Localized depth step: flat, short slope, flat.
                zlo, zhi = self.cfg.shallow_z[0], self.cfg.deep_z[1]
                z1 = float(np.clip(z + rng.choice([-1.0, 1.0]) * rng.uniform(0.04, 0.10), zlo, zhi))
                m1 = a + 0.40 * (b - a); m1[0] = z
                m2 = a + 0.60 * (b - a); m2[0] = z1
                bb = b.copy(); bb[0] = z1
                u = self._add_node(nodes, a, PHYSICAL_ENDPOINT, primitive="straight")
                c1 = self._add_node(nodes, m1, PHYSICAL_BEND, primitive="depth_step")
                c2 = self._add_node(nodes, m2, PHYSICAL_BEND, primitive="depth_step")
                v = self._add_node(nodes, bb, PHYSICAL_ENDPOINT, primitive="straight")
                self._add_edge(edges, u, c1, rng, radius=radius, material=material)
                self._add_edge(edges, c1, c2, rng, radius=radius, material=material)
                self._add_edge(edges, c2, v, rng, radius=radius, material=material)
                return True
            u = self._add_node(nodes, a, PHYSICAL_ENDPOINT, primitive="straight")
            v = self._add_node(nodes, b, PHYSICAL_ENDPOINT, primitive="straight")
            self._add_edge(edges, u, v, rng, radius=radius, material=material,
                           shape=EdgeShape.STRAIGHT)
            return True
        return False

    def _sample_diagonal_pair(self, rng: np.random.Generator, *, z: float) -> tuple[np.ndarray, np.ndarray]:
        """Diagonal pipe at constant depth through a core point, extended to the outer bounds."""
        center = self._sample_core_point(rng, z=z, margin=0.10)
        for _ in range(16):                        # reject angles within 12 deg of an axis
            ang = float(rng.uniform(0.0, 2 * np.pi))
            a90 = np.degrees(ang) % 90.0
            if 12.0 <= a90 <= 78.0:
                break
        d = np.array([0.0, float(np.cos(ang)), float(np.sin(ang))])
        a = self._ray_to_full_or_length(center, -d, rng); a[0] = z
        b = self._ray_to_full_or_length(center, d, rng); b[0] = z
        return a, b

    def _add_l_shape(self, rng: np.random.Generator, nodes: list[NodeDraft], edges: list[EdgeDraft]) -> bool:
        """L shape: corner inside the core, both arms run to the outer halo boundary."""
        for _ in range(8):
            z = self._sample_depth(rng)
            corner = self._sample_core_point(rng, z=z, margin=0.06)
            signs = rng.choice([-1.0, 1.0], size=2, replace=True)
            if rng.random() < 0.5:
                dir_a = np.array([0.0, float(signs[0]), 0.0])
                dir_b = np.array([0.0, 0.0, float(signs[1])])
            else:
                dir_a = np.array([0.0, 0.0, float(signs[0])])
                dir_b = np.array([0.0, float(signs[1]), 0.0])
            if rng.random() < self.cfg.free_orientation_prob:
                theta = float(rng.uniform(0.0, 2 * np.pi))
                dir_a, dir_b = _rot_yx(dir_a, theta), _rot_yx(dir_b, theta)
            a = self._ray_to_full_or_length(corner, dir_a, rng)
            b = self._ray_to_full_or_length(corner, dir_b, rng)
            radius, material = self._sample_radius(rng), self._sample_material(rng)
            if self._pipe_collides(a, corner, radius, nodes, edges) or \
               self._pipe_collides(corner, b, radius, nodes, edges):
                continue
            n_a = self._add_node(nodes, a, PHYSICAL_ENDPOINT, primitive="l_shape")
            n_c = self._add_node(nodes, corner, PHYSICAL_BEND, primitive="l_shape", bend_angle_deg=90.0)
            n_b = self._add_node(nodes, b, PHYSICAL_ENDPOINT, primitive="l_shape")
            self._add_edge(edges, n_a, n_c, rng, radius=radius, material=material)
            self._add_edge(edges, n_c, n_b, rng, radius=radius, material=material)
            return True
        return False

    def _add_t_junction(self, rng: np.random.Generator, nodes: list[NodeDraft], edges: list[EdgeDraft]) -> bool:
        for _ in range(8):
            z = self._sample_depth(rng)
            center = self._sample_core_point(rng, z=z, margin=0.07)
            dirs = [np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
            if rng.random() < 0.5:
                dirs = [np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])]
            if rng.random() < self.cfg.free_orientation_prob:
                theta = float(rng.uniform(0.0, 2 * np.pi))
                dirs = [_rot_yx(d, theta) for d in dirs]
            radius, material = self._sample_radius(rng), self._sample_material(rng)
            ends = [self._ray_to_full_or_length(center, d, rng) for d in dirs]
            if self._multi_branch_collides(center, [(e, radius) for e in ends],
                                            nodes, edges, allow_share=set()):
                continue
            c = self._add_node(nodes, center, PHYSICAL_JUNCTION, primitive="t_junction")
            for end in ends:
                e_id = self._add_node(nodes, end, PHYSICAL_ENDPOINT, primitive="t_junction")
                self._add_edge(edges, c, e_id, rng, radius=radius, material=material)
            return True
        return False

    def _add_x_cross(self, rng: np.random.Generator, nodes: list[NodeDraft], edges: list[EdgeDraft]) -> bool:
        for _ in range(8):
            z = self._sample_depth(rng)
            center = self._sample_core_point(rng, z=z, margin=0.08)
            radius, material = self._sample_radius(rng), self._sample_material(rng)
            if rng.random() < self.cfg.free_orientation_prob:
                rot = float(rng.uniform(0.0, 2 * np.pi))
            else:
                rot = 0.0 if rng.random() < 0.7 else float(rng.uniform(-0.3, 0.3))
            cs, sn = np.cos(rot), np.sin(rot)
            base_dirs = [
                np.array([0.0, cs,  sn]), np.array([0.0, -cs, -sn]),
                np.array([0.0, -sn, cs]), np.array([0.0,  sn, -cs]),
            ]
            ends = [self._ray_to_full_or_length(center, d, rng) for d in base_dirs]
            if self._multi_branch_collides(center, [(e, radius) for e in ends],
                                            nodes, edges, allow_share=set()):
                continue
            c = self._add_node(nodes, center, PHYSICAL_CROSSING,
                               primitive="x_cross", connected=True)
            for end in ends:
                e_id = self._add_node(nodes, end, PHYSICAL_ENDPOINT, primitive="x_cross")
                self._add_edge(edges, c, e_id, rng, radius=radius, material=material)
            return True
        return False

    def _add_y_junction(self, rng: np.random.Generator, nodes: list[NodeDraft], edges: list[EdgeDraft]) -> bool:
        """Y junction: three arms at 120 deg, optionally skewed."""
        for _ in range(8):
            z = self._sample_depth(rng)
            center = self._sample_core_point(rng, z=z, margin=0.07)
            radius, material = self._sample_radius(rng), self._sample_material(rng)
            base = float(rng.uniform(0.0, 2 * np.pi))
            skew = (rng.random() < 0.4)
            offsets_deg = [0.0, 120.0 + (float(rng.uniform(-15, 15)) if skew else 0.0),
                           240.0 + (float(rng.uniform(-15, 15)) if skew else 0.0)]
            ends = []
            for off in offsets_deg:
                ang = base + np.deg2rad(off)
                d = np.array([0.0, float(np.cos(ang)), float(np.sin(ang))])
                ends.append(self._ray_to_full_or_length(center, d, rng))
            if self._multi_branch_collides(center, [(e, radius) for e in ends],
                                            nodes, edges, allow_share=set()):
                continue
            c = self._add_node(nodes, center, PHYSICAL_JUNCTION, primitive="y_junction")
            for end in ends:
                e_id = self._add_node(nodes, end, PHYSICAL_ENDPOINT, primitive="y_junction")
                self._add_edge(edges, c, e_id, rng, radius=radius, material=material)
            return True
        return False

    def _add_multi_hub(self, rng: np.random.Generator, nodes: list[NodeDraft],
                       edges: list[EdgeDraft]) -> bool:
        """Hub with 4 to 6 branches."""
        for _ in range(8):
            z = self._sample_depth(rng)
            center = self._sample_core_point(rng, z=z, margin=0.08)
            radius, material = self._sample_radius(rng), self._sample_material(rng)
            degree = int(rng.choice([4, 5, 6], p=[0.4, 0.4, 0.2]))
            base = float(rng.uniform(0.0, 2 * np.pi))
            branches: list[tuple[np.ndarray, float]] = []
            for k in range(degree):
                ang = base + 2 * np.pi * k / degree + float(rng.uniform(-0.15, 0.15))
                tilt = float(rng.uniform(-0.2, 0.2))
                d = np.array([tilt, float(np.cos(ang)), float(np.sin(ang))])
                d = d / float(np.linalg.norm(d))
                end = self._ray_to_full_or_length(center, d, rng)
                # Branch radius never exceeds trunk radius * branch_radius_ratio_max.
                if rng.random() < 0.4:
                    r_branch = self._sample_radius(
                        rng, max_radius=radius * float(self.cfg.branch_radius_ratio_max))
                else:
                    r_branch = radius
                branches.append((end, r_branch))
            if self._multi_branch_collides(center, branches,
                                            nodes, edges, allow_share=set()):
                continue
            c = self._add_node(nodes, center, PHYSICAL_JUNCTION, primitive="multi_hub")
            for (end, r_branch) in branches:
                e_id = self._add_node(nodes, end, PHYSICAL_ENDPOINT, primitive="multi_hub")
                self._add_edge(edges, c, e_id, rng, radius=r_branch, material=material)
            return True
        return False

    def _add_branch_by_splitting_segment(
        self,
        rng: np.random.Generator,
        nodes: list[NodeDraft],
        edges: list[EdgeDraft],
    ) -> bool:
        for _ in range(8):
            edge = edges[int(rng.integers(0, len(edges)))]
            a = nodes[edge.u].pos
            b = nodes[edge.v].pos
            if np.linalg.norm(b - a) < 0.08:
                continue
            t = float(rng.uniform(0.25, 0.75))
            pos = (1.0 - t) * a + t * b
            pos[0] = 0.5 * (a[0] + b[0])
            base_dir = unit(b - a)
            candidate_dirs = [
                np.array([0.0, -base_dir[2], base_dir[1]]),
                np.array([0.0, base_dir[2], -base_dir[1]]),
            ]
            direction = unit(candidate_dirs[int(rng.integers(0, len(candidate_dirs)))])
            if self.cfg.branch_angle_jitter_deg > 0:               # oblique, Y-like branch
                jit = np.deg2rad(self.cfg.branch_angle_jitter_deg)
                direction = unit(_rot_yx(direction, float(rng.uniform(-jit, jit))))
            if np.linalg.norm(direction) < 1e-9:
                direction = np.array([0.0, 1.0, 0.0])
            end = self._ray_to_full_or_length(pos, direction, rng)
            # Branch radius is capped by the trunk; the branch inherits the trunk material.
            max_branch_r = edge.radius * float(self.cfg.branch_radius_ratio_max)
            radius = self._sample_radius(rng, max_radius=max_branch_r)
            material = edge.material
            # The split edge itself is skipped in the collision check.
            split_edge_share = {edge.u, edge.v}
            if self._pipe_collides(pos, end, radius, nodes, edges,
                                    allow_share=split_edge_share):
                continue
            j = self._add_node(nodes, pos, PHYSICAL_JUNCTION, primitive="branch_split")
            old_v = edge.v
            edge.v = j
            self._add_edge(edges, j, old_v, rng, radius=edge.radius,
                           material=edge.material, parallel_group=edge.parallel_group)
            e = self._add_node(nodes, end, PHYSICAL_ENDPOINT, primitive="branch_split")
            self._add_edge(edges, j, e, rng, radius=radius, material=material)
            return True
        return False

    def _add_parallel_pair(self, rng: np.random.Generator, nodes: list[NodeDraft],
                            edges: list[EdgeDraft]) -> bool:
        """Place a thin and a thick pipe at the same depth, nearly parallel and close together.
        Unlike ``_add_parallel_run``, the radius ratio and center distance are sampled jointly."""
        cfg = self.cfg
        for _ in range(24):
            # Thin radius and ratio give the thick radius; resample if out of range.
            r_thin = float(rng.uniform(*cfg.pair_thin_r))
            ratio = float(rng.uniform(*cfg.pair_ratio))
            r_thick = r_thin * ratio
            if not (cfg.pair_thick_r[0] <= r_thick <= cfg.pair_thick_r[1]):
                continue
            # Lower bound must clear the final collision check in make_graph.
            d_lo = max(cfg.pair_center_dist[0],
                       r_thin + r_thick + cfg.pair_clearance)
            d_hi = cfg.pair_center_dist[1]
            if d_lo > d_hi:
                continue
            dist = float(d_lo + (d_hi - d_lo)
                         * rng.random() ** float(cfg.pair_dist_skew))
            # Axis-aligned by default, random in-plane angle with pair_diag_prob.
            z = self._sample_depth(rng)
            if rng.random() < cfg.pair_diag_prob:
                ang = float(rng.uniform(0.0, 2 * np.pi))
            else:
                ang = 0.0 if rng.random() < 0.5 else 0.5 * np.pi
            d_vec = np.array([0.0, float(np.cos(ang)), float(np.sin(ang))])
            n_vec = np.array([0.0, -d_vec[2], d_vec[1]])
            # Pipe A passes a core point; B is offset by dist and rotated by a small angle.
            c_a = self._sample_core_point(rng, z=z, margin=0.05)
            cands = []
            for sgn in (1.0, -1.0):
                cb = c_a + sgn * dist * n_vec
                if (self.core_lo[1] - 0.02 <= cb[1] <= self.core_hi[1] + 0.02
                        and self.core_lo[2] - 0.02 <= cb[2] <= self.core_hi[2] + 0.02):
                    cands.append(cb)
            if not cands:
                continue
            c_b = cands[int(rng.integers(0, len(cands)))]
            delta = np.deg2rad(float(rng.uniform(-cfg.pair_angle_deg,
                                                  cfg.pair_angle_deg)))
            d_vec_b = _rot_yx(d_vec, delta)
            a0 = self._ray_to_full_or_length(c_a, -d_vec, rng); a0[0] = z
            a1 = self._ray_to_full_or_length(c_a, d_vec, rng); a1[0] = z
            b0 = self._ray_to_full_or_length(c_b, -d_vec_b, rng); b0[0] = z
            b1 = self._ray_to_full_or_length(c_b, d_vec_b, rng); b1[0] = z
            # The angle brings far ends closer, so check the true minimum gap.
            if self._seg_seg_distance(a0, a1, b0, b1) < r_thin + r_thick + cfg.pair_clearance:
                continue
            swap = bool(rng.random() < 0.5)     # which side the thick pipe is on
            r_a, r_b = (r_thick, r_thin) if swap else (r_thin, r_thick)
            if self._pipe_collides(a0, a1, r_a, nodes, edges) or \
               self._pipe_collides(b0, b1, r_b, nodes, edges):
                continue
            # With pair_worstcase_prob, a weak reflector (thin PVC/CONCRETE) sits next to
            # a thick steel pipe. Only when more than one material is enabled.
            _mats_on = sum(1 for _w in cfg.material_weights.values() if _w > 0)
            if _mats_on > 1 and rng.random() < cfg.pair_worstcase_prob:
                m_thin = "PVC" if rng.random() < 0.5 else "CONCRETE"
                m_thick = "STEEL"
            else:
                m_thin = self._sample_material(rng)
                m_thick = self._sample_material(rng)
            m_a, m_b = (m_thick, m_thin) if swap else (m_thin, m_thick)
            ua = self._add_node(nodes, a0, PHYSICAL_ENDPOINT, primitive="parallel_pair")
            va = self._add_node(nodes, a1, PHYSICAL_ENDPOINT, primitive="parallel_pair")
            eid_a = self._add_edge(edges, ua, va, rng, radius=r_a, material=m_a,
                                    shape=EdgeShape.STRAIGHT)
            edges[eid_a].parallel_group = eid_a
            ub = self._add_node(nodes, b0, PHYSICAL_ENDPOINT, primitive="parallel_pair")
            vb = self._add_node(nodes, b1, PHYSICAL_ENDPOINT, primitive="parallel_pair")
            self._add_edge(edges, ub, vb, rng, radius=r_b, material=m_b,
                            shape=EdgeShape.STRAIGHT, parallel_group=eid_a)
            return True
        return False

    def _add_parallel_run(self, rng: np.random.Generator, nodes: list[NodeDraft], edges: list[EdgeDraft]) -> bool:
        """Offset copy of an edge whose ends both lie on the outer halo boundary.
        Near-miss mode allows a smaller collision margin."""
        def _at_halo(pos: np.ndarray) -> bool:
            tol = 1e-4
            for axis in (1, 2):
                if abs(pos[axis] - self.full_lo[axis]) < tol or \
                   abs(pos[axis] - self.full_hi[axis]) < tol:
                    return True
            return False

        candidates = [e for e in edges
                      if _at_halo(nodes[e.u].pos) and _at_halo(nodes[e.v].pos)]
        if not candidates:
            return False
        for _ in range(8):
            ref = candidates[int(rng.integers(0, len(candidates)))]
            a = nodes[ref.u].pos
            b = nodes[ref.v].pos
            tangent = unit(b - a)
            normal = unit(np.array([0.0, -tangent[2], tangent[1]]))
            if np.linalg.norm(normal) < 1e-9:
                continue
            near_miss = rng.random() < 0.25
            offset = (self.cfg.parallel_offset if not near_miss
                      else max(self.cfg.near_miss_offset,
                                ref.radius + self._sample_radius(rng) + 0.005))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            offset_vec = sign * offset * normal
            a2 = a + offset_vec; b2 = b + offset_vec
            a2_halo = self._ray_to_full_or_length(a2, -tangent, rng)
            b2_halo = self._ray_to_full_or_length(b2,  tangent, rng)
            radius = self._sample_radius(rng)
            material = self._sample_material(rng)
            if near_miss:
                # Temporarily shrink the margin to 30%.
                old_margin = self.cfg.collision_margin
                self.cfg.collision_margin = max(0.001, old_margin * 0.3)
                try:
                    collides = self._pipe_collides(a2_halo, b2_halo, radius, nodes, edges)
                finally:
                    self.cfg.collision_margin = old_margin
            else:
                collides = self._pipe_collides(a2_halo, b2_halo, radius, nodes, edges)
            if collides:
                continue
            u = self._add_node(nodes, a2_halo, PHYSICAL_ENDPOINT, primitive="parallel")
            v = self._add_node(nodes, b2_halo, PHYSICAL_ENDPOINT, primitive="parallel")
            group = ref.parallel_group if ref.parallel_group >= 0 else ref.id
            ref.parallel_group = group
            self._add_edge(edges, u, v, rng, radius=radius, material=material,
                           parallel_group=group)
            return True
        return False

    def _add_riser(self, rng: np.random.Generator, nodes: list[NodeDraft], edges: list[EdgeDraft]) -> bool:
        """Depth ramp: both ends on the outer halo boundary at different depths."""
        for _ in range(8):
            z0, z1 = sorted([float(rng.uniform(*self.cfg.riser_z_range)) for _ in range(2)])
            if abs(z1 - z0) < 0.06:
                z1 = min(self.cfg.riser_z_range[1], z0 + 0.08)
            if rng.random() < 0.5:
                x = float(rng.uniform(self.core_lo[2] + 0.05, self.core_hi[2] - 0.05))
                a = np.array([z0, self.full_lo[1], x])
                b = np.array([z1, self.full_hi[1], x])
            else:
                y = float(rng.uniform(self.core_lo[1] + 0.05, self.core_hi[1] - 0.05))
                a = np.array([z0, y, self.full_lo[2]])
                b = np.array([z1, y, self.full_hi[2]])
            radius = self._sample_radius(rng)
            if self._pipe_collides(a, b, radius, nodes, edges):
                continue
            u = self._add_node(nodes, a, PHYSICAL_ENDPOINT, primitive="riser")
            v = self._add_node(nodes, b, PHYSICAL_ENDPOINT, primitive="riser")
            self._add_edge(edges, u, v, rng, radius=radius, shape=EdgeShape.RISER)
            return True
        return False

    def _add_false_crossing(self, rng: np.random.Generator, nodes: list[NodeDraft], edges: list[EdgeDraft]) -> bool:
        """Two pipes at different depths that cross in plan view but do not connect."""
        for _ in range(8):
            z_a = self._sample_depth(rng, layer="shallow")
            z_b = self._sample_depth(rng, layer="deep")
            if abs(z_a - z_b) < self.cfg.cross_layer_dz:
                continue
            center_y = float(rng.uniform(self.core_lo[1] + 0.08, self.core_hi[1] - 0.08))
            center_x = float(rng.uniform(self.core_lo[2] + 0.08, self.core_hi[2] - 0.08))
            a0 = np.array([z_a, self.full_lo[1], center_x])
            a1 = np.array([z_a, self.full_hi[1], center_x])
            b0 = np.array([z_b, center_y, self.full_lo[2]])
            b1 = np.array([z_b, center_y, self.full_hi[2]])
            ra = self._sample_radius(rng); rb = self._sample_radius(rng)
            if self._pipe_collides(a0, a1, ra, nodes, edges) or \
               self._pipe_collides(b0, b1, rb, nodes, edges):
                continue
            for (p0, p1, r) in ((a0, a1, ra), (b0, b1, rb)):
                u = self._add_node(nodes, p0, PHYSICAL_ENDPOINT, primitive="false_crossing")
                v = self._add_node(nodes, p1, PHYSICAL_ENDPOINT, primitive="false_crossing")
                self._add_edge(edges, u, v, rng, radius=r)
            return True
        return False

    def _add_node(self, nodes: list[NodeDraft], pos: np.ndarray, physical_kind: str, **attrs: Any) -> int:
        node_id = len(nodes)
        nodes.append(NodeDraft(node_id, np.asarray(pos, dtype=np.float64), physical_kind, True, dict(attrs)))
        return node_id

    def _add_edge(
        self,
        edges: list[EdgeDraft],
        u: int,
        v: int,
        rng: np.random.Generator,
        *,
        radius: float | None = None,
        material: str | None = None,
        shape: EdgeShape = EdgeShape.STRAIGHT,
        parallel_group: int = -1,
    ) -> int:
        edge_id = len(edges)
        edges.append(EdgeDraft(
            id=edge_id,
            u=u,
            v=v,
            radius=float(radius if radius is not None else self._sample_radius(rng)),
            material=str(material if material is not None else self._sample_material(rng)),
            shape=shape,
            parallel_group=parallel_group,
        ))
        return edge_id

    def _sample_horizontal_pair(self, rng: np.random.Generator, *, z: float, through_core: bool) -> tuple[np.ndarray, np.ndarray]:
        axis = int(rng.integers(1, 3))
        if axis == 1:
            y0, y1 = self.full_lo[1], self.full_hi[1]
            x = float(rng.uniform(self.core_lo[2] + 0.03, self.core_hi[2] - 0.03))
            return np.array([z, y0, x]), np.array([z, y1, x])
        x0, x1 = self.full_lo[2], self.full_hi[2]
        y = float(rng.uniform(self.core_lo[1] + 0.03, self.core_hi[1] - 0.03))
        return np.array([z, y, x0]), np.array([z, y, x1])

    def _sample_core_point(self, rng: np.random.Generator, *, z: float, margin: float) -> np.ndarray:
        return np.array([
            z,
            float(rng.uniform(self.core_lo[1] + margin, self.core_hi[1] - margin)),
            float(rng.uniform(self.core_lo[2] + margin, self.core_hi[2] - margin)),
        ])

    def _ray_to_full_or_length(self, start: np.ndarray, direction: np.ndarray,
                                rng: np.random.Generator) -> np.ndarray:
        """Extend a ray to the outer halo boundary, so no pipe ends inside the core."""
        direction = unit(direction)
        hit = ray_box_exit(start, direction, self.full_lo, self.full_hi)
        if hit is not None:
            return hit
        # Fallback when the ray misses all lateral faces.
        length = 1.0
        return clamp_zyx(start + length * direction, self.full_lo, self.full_hi)

    def _sample_radius(self, rng: np.random.Generator,
                       max_radius: float | None = None) -> float:
        """Sample a radius (m) from the thin/normal/thick/xthick classes, capped by max_radius."""
        names = ["thin", "normal", "thick", "xthick"]
        weights = np.array([self.cfg.thin_prob, self.cfg.normal_prob,
                             self.cfg.thick_prob, self.cfg.xthick_prob],
                            dtype=np.float64)
        if max_radius is not None:
            for i, name in enumerate(names):
                lo, _hi = getattr(self.cfg, f"r_{name}")
                if lo > max_radius:
                    weights[i] = 0.0
        if weights.sum() < 1e-9:
            # No class fits: use the thin class clamped to max_radius.
            lo, hi = self.cfg.r_thin
            r = float(rng.uniform(lo, hi))
            return min(r, max_radius) if max_radius is not None else r
        weights = weights / weights.sum()
        picked = str(rng.choice(names, p=weights))
        lo, hi = getattr(self.cfg, f"r_{picked}")
        if max_radius is not None:
            hi = min(hi, max_radius)
            lo = min(lo, hi)
        return float(rng.uniform(lo, hi))

    def _sample_material(self, rng: np.random.Generator) -> str:
        names = list(self.cfg.material_weights)
        weights = np.asarray([self.cfg.material_weights[name] for name in names], dtype=np.float64)
        weights /= max(float(weights.sum()), 1e-12)
        return str(rng.choice(names, p=weights))

    def _sample_depth(self, rng: np.random.Generator, layer: str | None = None) -> float:
        if layer == "shallow":
            return float(rng.uniform(*self.cfg.shallow_z))
        if layer == "deep":
            return float(rng.uniform(*self.cfg.deep_z))
        return float(rng.uniform(*self.cfg.shallow_z if rng.random() < 0.5 else self.cfg.deep_z))


def drafts_to_graph(
    nodes_draft: list[NodeDraft],
    edges_draft: list[EdgeDraft],
    *,
    cfg: GenConfig,
    graph_id: str = "synthetic",
    metadata: dict[str, Any] | None = None,
) -> CanonicalGraph:
    """Condense a physical design graph into a canonical STEP-GRAPH/1.0 graph."""

    adjacency: dict[int, list[int]] = defaultdict(list)
    edge_by_id = {edge.id: edge for edge in edges_draft}
    for edge in edges_draft:
        adjacency[edge.u].append(edge.id)
        adjacency[edge.v].append(edge.id)

    terminals = {
        node.id
        for node in nodes_draft
        if node.physical_kind != PHYSICAL_BEND or len(adjacency[node.id]) != 2
    }
    node_id_to_canonical = {old_id: idx for idx, old_id in enumerate(sorted(terminals))}
    canonical_nodes: list[CanonicalNode] = []
    for old_id in sorted(terminals):
        node = nodes_draft[old_id]
        canonical_nodes.append(CanonicalNode(
            id=node_id_to_canonical[old_id],
            pos=node.pos.tolist(),
            node_kind=canonical_kind(node),
            depth=float(node.pos[0]),
            material_at_node="UNK",
            confidence=1.0,
            observed=True,
            aux_fork_label=node.physical_kind if node.physical_kind in {PHYSICAL_CROSSING, PHYSICAL_BEND} else None,
        ))

    visited_edges: set[int] = set()
    canonical_edges: list[CanonicalEdge] = []
    seen_pairs: set[tuple[int, int]] = set()
    for terminal in sorted(terminals):
        for edge_id in adjacency[terminal]:
            if edge_id in visited_edges:
                continue
            path_nodes, path_edges = walk_until_terminal(terminal, edge_id, nodes_draft, edge_by_id, adjacency, terminals)
            visited_edges.update(path_edges)
            if len(path_nodes) < 2:
                continue
            start, end = path_nodes[0], path_nodes[-1]
            if start not in node_id_to_canonical or end not in node_id_to_canonical or start == end:
                continue
            u = node_id_to_canonical[start]
            v = node_id_to_canonical[end]
            key = edge_key(u, v)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            poly = np.stack([nodes_draft[nid].pos for nid in path_nodes], axis=0)
            radius_a, radius_b = radius_for_path(path_edges, edge_by_id)
            tmpl = sample_edge_template(np.random.default_rng(0), EdgeShape.STRAIGHT, radius_a, radius_b, material_for_path(path_edges, edge_by_id))
            radius_profile = sample_radius_profile(poly, tmpl.radius_at_a, tmpl.radius_at_b)
            canonical_edges.append(CanonicalEdge(
                id=len(canonical_edges),
                u=u,
                v=v,
                polyline=poly.tolist(),
                radius_profile=radius_profile,
                depth_profile=sample_depth_profile(poly),
                material=tmpl.material_a,
                parallel_group=parallel_group_for_path(path_edges, edge_by_id),
                observed=True,
            ))

    # Two primitives can end at the same halo point and duplicate a (u, v) pair.
    # Clean graphs allow no multi-edges, so keep the first.
    deduped: list[CanonicalEdge] = []
    seen_keys: set[tuple[int, int]] = set()
    for ed in canonical_edges:
        k = edge_key(ed.u, ed.v)
        if k in seen_keys or ed.u == ed.v:
            continue
        seen_keys.add(k)
        deduped.append(ed)
    for i, ed in enumerate(deduped):
        ed.id = i

    graph = CanonicalGraph(
        graph_id=graph_id,
        nodes=canonical_nodes,
        edges=deduped,
        metadata={
            "source": "topocognnet.procedural.topology",
            "tier": cfg.tier,
            "generator": "physical_node_first_v2",
            "core": {
                "shape": list(cfg.core_shape),
                "spacing": list(cfg.core_spacing),
                "origin": list(cfg.core_origin),
            },
            "halo_margin_m": cfg.halo_margin_m,
            "physical_nodes": [node_to_dict(node) for node in nodes_draft],
            "physical_edges": [edge_to_dict(edge) for edge in edges_draft],
            "node_policy": {
                "true_nodes": "ENDPOINT/BEND/JUNCTION/CROSSING are sampled before pipes.",
                "bend_export": "BEND nodes are preserved in metadata and folded into canonical edge polylines.",
                "temporary_boundary": "BOUNDARY nodes are created only by core cropping and marked frontier=True.",
            },
            **(metadata or {}),
        },
    )
    graph.refresh_geometry()
    graph.validate(clean=True)
    return graph


def walk_until_terminal(
    start_node: int,
    first_edge_id: int,
    nodes: list[NodeDraft],
    edge_by_id: dict[int, EdgeDraft],
    adjacency: dict[int, list[int]],
    terminals: set[int],
) -> tuple[list[int], list[int]]:
    path_nodes = [start_node]
    path_edges: list[int] = []
    current = start_node
    edge_id = first_edge_id
    seen: set[tuple[int, int]] = set()
    while True:
        if (current, edge_id) in seen:
            break
        seen.add((current, edge_id))
        edge = edge_by_id[edge_id]
        nxt = edge.v if edge.u == current else edge.u
        path_edges.append(edge_id)
        path_nodes.append(nxt)
        if nxt in terminals and nxt != start_node:
            break
        candidates = [eid for eid in adjacency[nxt] if eid != edge_id]
        if len(candidates) != 1:
            break
        current = nxt
        edge_id = candidates[0]
    return path_nodes, path_edges


def canonical_kind(node: NodeDraft) -> str:
    if node.physical_kind in {PHYSICAL_JUNCTION, PHYSICAL_CROSSING}:
        return NodeKind.JUNCTION.value
    if node.physical_kind == PHYSICAL_STRUCTURE_PORT:
        return NodeKind.STRUCTURE_PORT.value
    return NodeKind.ENDPOINT.value


def radius_for_path(path_edges: list[int], edge_by_id: dict[int, EdgeDraft]) -> tuple[float, float]:
    radii = [float(edge_by_id[eid].radius) for eid in path_edges]
    if not radii:
        return 0.02, 0.02
    return radii[0], radii[-1]


def material_for_path(path_edges: list[int], edge_by_id: dict[int, EdgeDraft]) -> str:
    if not path_edges:
        return "UNK"
    materials = [edge_by_id[eid].material for eid in path_edges]
    return max(set(materials), key=materials.count)


def parallel_group_for_path(path_edges: list[int], edge_by_id: dict[int, EdgeDraft]) -> int:
    groups = [edge_by_id[eid].parallel_group for eid in path_edges if edge_by_id[eid].parallel_group >= 0]
    return groups[0] if groups else -1


def node_to_dict(node: NodeDraft) -> dict[str, Any]:
    return {
        "id": int(node.id),
        "pos": [float(v) for v in node.pos],
        "physical_kind": node.physical_kind,
        "permanent": bool(node.permanent),
        "attrs": dict(node.attrs),
    }


def edge_to_dict(edge: EdgeDraft) -> dict[str, Any]:
    return {
        "id": int(edge.id),
        "u": int(edge.u),
        "v": int(edge.v),
        "radius": float(edge.radius),
        "material": edge.material,
        "shape": edge.shape.value,
        "parallel_group": int(edge.parallel_group),
        "attrs": dict(edge.attrs),
    }


def collapse_degree2_nodes(graph: CanonicalGraph) -> CanonicalGraph:
    """Fold degree-2 canonical nodes into edge polylines (needed after cropping)."""

    graph = graph.copy()
    changed = True
    safety = 0
    safety_max = 200
    while changed and safety < safety_max:
        graph.refresh_geometry()
        changed = False
        safety += 1
        incident: dict[int, list[CanonicalEdge]] = {node.id: [] for node in graph.nodes}
        for edge in graph.edges:
            if edge.exists:
                incident.setdefault(edge.u, []).append(edge)
                incident.setdefault(edge.v, []).append(edge)
        for node in list(graph.nodes):
            rows = incident.get(node.id, [])
            if len(rows) != 2:
                continue
            e1, e2 = rows
            a = e1.v if e1.u == node.id else e1.u
            b = e2.v if e2.u == node.id else e2.u
            if a == b:
                continue
            # Folding would create a multi-edge if a-b already exists. A BOUNDARY node is a
            # crop artifact, so drop it with its two edges; otherwise drop the direct a-b edge.
            existing_id = graph.edge_map().get(edge_key(a, b))
            if existing_id is not None:
                if node.node_kind == NodeKind.BOUNDARY.value:
                    drop_ids = {e1.id, e2.id}
                    graph.nodes = [nd for nd in graph.nodes if nd.id != node.id]
                    graph.edges = [edge for edge in graph.edges if edge.id not in drop_ids]
                    renumber_graph(graph)
                else:
                    graph.edges = [edge for edge in graph.edges if edge.id != existing_id]
                changed = True
                break
            p1 = orient_polyline(e1, a, node.id)
            p2 = orient_polyline(e2, node.id, b)
            r1 = orient_profile(e1.radius_profile, e1.u == a)
            r2 = orient_profile(e2.radius_profile, e2.u == node.id)
            poly = p1 + p2[1:]
            radius = r1 + r2[1:]
            keep_nodes = [candidate for candidate in graph.nodes if candidate.id != node.id]
            keep_edges = [edge for edge in graph.edges if edge.id not in {e1.id, e2.id}]
            keep_edges.append(CanonicalEdge(
                id=max([edge.id for edge in keep_edges], default=-1) + 1,
                u=a,
                v=b,
                polyline=poly,
                radius_profile=radius,
                depth_profile=[pt[0] for pt in poly],
                material=e1.material if e1.material == e2.material else e1.material,
                parallel_group=e1.parallel_group if e1.parallel_group == e2.parallel_group else -1,
                observed=e1.observed and e2.observed,
                frontier=e1.frontier or e2.frontier,
            ))
            graph = CanonicalGraph(graph.graph_id, keep_nodes, keep_edges, dict(graph.metadata), graph.schema_version)
            renumber_graph(graph)
            changed = True
            break
    graph.refresh_geometry()
    return graph


def orient_polyline(edge: CanonicalEdge, start: int, end: int) -> list[list[float]]:
    if edge.u == start and edge.v == end:
        return [list(p) for p in edge.polyline]
    if edge.u == end and edge.v == start:
        return [list(p) for p in reversed(edge.polyline)]
    raise ValueError(f"edge {edge.id} does not connect {start}->{end}")


def orient_profile(profile: list[float], forward: bool) -> list[float]:
    values = [float(v) for v in profile]
    return values if forward else list(reversed(values))


def renumber_graph(graph: CanonicalGraph) -> None:
    old_to_new = {node.id: idx for idx, node in enumerate(sorted(graph.nodes, key=lambda n: n.id))}
    for node in graph.nodes:
        node.id = old_to_new[node.id]
    for idx, edge in enumerate(sorted(graph.edges, key=lambda e: e.id)):
        edge.id = idx
        edge.u = old_to_new[edge.u]
        edge.v = old_to_new[edge.v]


def ray_box_exit(pos: np.ndarray, direction: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                 *, lateral_only: bool = True) -> np.ndarray | None:
    """First exit point of a ray from the box. With lateral_only, only the y and x faces
    count, so pipes never leave through the ground surface or the bottom."""
    axes = [1, 2] if lateral_only else [0, 1, 2]
    ts: list[float] = []
    for axis in axes:
        if abs(direction[axis]) < 1e-9:
            continue
        for bound in (lo[axis], hi[axis]):
            t = float((bound - pos[axis]) / direction[axis])
            if t <= 0.04:
                continue
            candidate = pos + t * direction
            # Only y/x are checked here; z is clamped below.
            ok_yx = (lo[1] - 1e-7 <= candidate[1] <= hi[1] + 1e-7) and \
                    (lo[2] - 1e-7 <= candidate[2] <= hi[2] + 1e-7)
            if ok_yx:
                ts.append(t)
    if not ts:
        return None
    return clamp_zyx(pos + min(ts) * direction, lo, hi)


def clamp_zyx(pos: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(np.asarray(pos, dtype=np.float64), lo), hi)


def unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return np.asarray(vector, dtype=np.float64) / norm
