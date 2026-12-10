"""Survey-scale clean pipe maps built with the same topology grammar as the patch scenes.

Long trunks form the backbone, so most 32 cm patches are simple and junctions or crossings
are sparse. Only the graph is produced (no voxels); metadata carries the volume and
patch size used for patch-wise corruption.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

from .topology import GenConfig, TopologyGenerator

CONFIG = Path("topocognnet/procedural/configs/scene.yaml")
PATCH_M = 0.32          # lateral size of one patch core, m
DEPTH_M = 0.24


class GrammarMapGenerator:
    """Scale TopologyGenerator to a full map with sparse complex regions."""

    def __init__(self, map_size_m: float = 4.0, *,
                 pipes_per_m2: float = 1.1,        # primitives per square meter
                 junction_prob: float = 0.28,      # lower than the patch-scene medium tier (0.6)
                 crossing_prob: float = 0.14,
                 parallel_prob: float = 0.08,
                 riser_prob: float = 0.12,
                 multi_branch_prob: float = 0.05,
                 free_orientation_prob: float = 0.025,
                 branch_angle_jitter_deg: float = 5.0,  # branches stay near perpendicular
                 depth_slope_prob: float = 0.22,
                 inplane_diag_prob: float = 0.055,
                 tier: str = "medium"):
        self.map_size_m = map_size_m
        base = GenConfig.from_yaml(CONFIG, tier=tier)
        # No multi-hubs, more L bends, fewer Y junctions (their 120 deg arms are oblique).
        fw = dict(base.family_weights); fw.pop("multi_hub", None)
        fw["l_shape"] = fw.get("l_shape", 0.20) * 3.0
        fw["y_junction"] = fw.get("y_junction", 0.20) * 0.25
        s = sum(fw.values()) or 1.0
        fw = {k: v / s for k, v in fw.items()}
        n_vox = int(round(map_size_m / base.core_spacing[1]))
        n_prim = int(pipes_per_m2 * map_size_m * map_size_m)
        self.cfg = dataclasses.replace(
            base,
            core_shape=(base.core_shape[0], n_vox, n_vox),   # same depth, map-sized laterally
            n_primitives=(int(n_prim * 0.85), int(n_prim * 1.15)),
            junction_prob=junction_prob, crossing_prob=crossing_prob,
            parallel_prob=parallel_prob, riser_prob=riser_prob,
            multi_branch_prob=multi_branch_prob, family_weights=fw,
            free_orientation_prob=free_orientation_prob,
            branch_angle_jitter_deg=branch_angle_jitter_deg,
            depth_slope_prob=depth_slope_prob,
            inplane_diag_prob=inplane_diag_prob)

    def generate(self, map_id: str, *, seed: int, family: str | None = None):
        g = TopologyGenerator(self.cfg).make_graph(seed, graph_id=map_id)
        g.metadata = dict(g.metadata or {})
        g.metadata["volume"] = {
            "origin": [0.0, 0.0, 0.0],
            "size": [DEPTH_M, self.map_size_m, self.map_size_m],
            "patch_size": [DEPTH_M, PATCH_M, PATCH_M],
            "patch_grid_shape": [1,
                                 int(self.map_size_m / PATCH_M) + 1,
                                 int(self.map_size_m / PATCH_M) + 1],
        }
        g.metadata["generator"] = "grammar_map_v1"
        return g
