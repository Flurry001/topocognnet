"""Apply the Corruption Injector to a clean survey map patch by patch (32 cm) and reassemble it.

Patch seams leave boundary nodes that the Graph Refiner later merges.
"""
from __future__ import annotations

import dataclasses
from dataclasses import asdict
from pathlib import Path

import numpy as np

from topocognnet.procedural.topology import GenConfig
from topocognnet.procedural.core_crop import crop_graph_to_core
from .edge_corruptor import EdgeCorruptor

PATCH_M = 0.32
_BASE = None


def _base_cfg() -> GenConfig:
    global _BASE
    if _BASE is None:
        _BASE = GenConfig.from_yaml(Path("topocognnet/procedural/configs/scene.yaml"), tier="medium")
    return _BASE


def corrupt_map(map_graph, corruptor: EdgeCorruptor, *, patch_m: float = PATCH_M,
                severity: float = 1.0, cache: dict | None = None):
    """Corrupt a clean CanonicalGraph map; returns (noisy map dict, per-patch info list).

    cache: optional {(py, px): (noisy_patch, info)} so each patch is corrupted only once.
    """
    vol = (map_graph.metadata or {}).get("volume", {})
    size = vol.get("size", [0.24, 4.0, 4.0])
    ny = int(np.ceil(size[1] / patch_m)); nx = int(np.ceil(size[2] / patch_m))
    base = _base_cfg()

    all_nodes, all_edges, infos = [], [], []
    nid = eid = 0
    for py in range(ny):
        for px in range(nx):
            cfg = dataclasses.replace(base, core_origin=(0.0, py * patch_m, px * patch_m))
            crop = crop_graph_to_core(map_graph, cfg, graph_id=f"{map_graph.graph_id}_p{py}_{px}")
            if not crop.graph.edges:
                continue
            pk = (py, px)
            if cache is not None and pk in cache:
                noisy, info = cache[pk]
            else:
                noisy, info = corruptor.corrupt(asdict(crop.graph), severity=severity)
                if cache is not None:
                    cache[pk] = (noisy, info)
            infos.append({"patch": [py, px], **info})
            remap = {}
            for n in noisy["nodes"]:
                remap[n["id"]] = nid
                n = dict(n); n["id"] = nid; n["patch"] = [py, px]
                all_nodes.append(n); nid += 1
            for e in noisy["edges"]:
                if e["u"] not in remap or e["v"] not in remap:
                    continue
                e = dict(e); e["id"] = eid; e["u"] = remap[e["u"]]; e["v"] = remap[e["v"]]
                e["patch"] = [py, px]
                all_edges.append(e); eid += 1

    noisy_map = {
        "graph_id": f"{map_graph.graph_id}_noisy",
        "nodes": all_nodes, "edges": all_edges,
        "metadata": {**(map_graph.metadata or {}), "source": "edge_corruptor.map_apply",
                     "patch_grid": [ny, nx], "n_patches": len(infos)},
    }
    return noisy_map, infos
