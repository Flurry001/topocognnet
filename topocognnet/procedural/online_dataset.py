"""Progressive Graph Refiner samples that mimic a GPR scanning a map patch by patch.

The map is corrupted once, then a snake-order scan reveals patches over time. Each sample holds
{step, coverage, G_visible (noisy), G_clean, frontier_patches}.
"""
from __future__ import annotations

from dataclasses import asdict

from topocognnet.corruption.map_apply import corrupt_map


def _scan_order(ny: int, nx: int):
    """Snake-order raster over the patch grid, as a GPR scans."""
    order = []
    for py in range(ny):
        cols = range(nx) if py % 2 == 0 else range(nx - 1, -1, -1)
        for px in cols:
            order.append((py, px))
    return order


def generate_online_samples(clean_map, corruptor, *, stride: int = 1, severity: float = 1.0):
    """clean_map: CanonicalGraph. Returns list of progressive samples (dicts)."""
    noisy, _ = corrupt_map(clean_map, corruptor, severity=severity)
    ny, nx = noisy["metadata"]["patch_grid"]
    clean_dict = asdict(clean_map)
    order = _scan_order(ny, nx)
    nodes_by_patch = {}
    for n in noisy["nodes"]:
        nodes_by_patch.setdefault(tuple(n.get("patch", (-1, -1))), []).append(n)

    samples, scanned = [], set()
    for t, pk in enumerate(order):
        scanned.add(pk)
        is_last = t == len(order) - 1
        if (t + 1) % stride != 0 and not is_last:
            continue
        vis_nodes = [n for n in noisy["nodes"] if tuple(n.get("patch", (-1, -1))) in scanned]
        vis_ids = {n["id"] for n in vis_nodes}
        vis_edges = [e for e in noisy["edges"] if e["u"] in vis_ids and e["v"] in vis_ids]
        # frontier = scanned patches next to an unscanned patch
        frontier = [list(p) for p in scanned
                    if any((p[0] + dy, p[1] + dx) not in scanned and 0 <= p[0] + dy < ny and 0 <= p[1] + dx < nx
                           for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)))]
        samples.append({
            "map_id": clean_map.graph_id, "step": t, "coverage": len(scanned) / len(order),
            "G_visible": {"nodes": vis_nodes, "edges": vis_edges},
            "G_clean": clean_dict, "frontier_patches": frontier,
        })
    return samples
