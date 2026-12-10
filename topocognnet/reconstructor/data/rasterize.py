"""Rasterize a hand-written Scene into the dense ground-truth fields of the Patch Reconstructor.

Voxel order is [D=z, H=y, W=x] and world coordinates are (z, y, x) in meters. R_gt (meters) and
T_gt [3,D,H,W] are set on skeleton voxels only; Jt_gt is -1 away from nodes; M_gt 0 = unknown.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .scene_schema import Edge, Graph, Node, Pipe, Scene, Volume


@dataclass
class Schema:
    node_types: dict[str, int]
    sem_classes: dict[str, int]
    material_classes: dict[str, int]

    @classmethod
    def load(cls, path: str | Path) -> "Schema":
        with open(path) as f:
            d = yaml.safe_load(f)
        node_types = {k: int(v["id"]) for k, v in d["node_types"].items()}
        sem = {k: int(v) for k, v in d["sem_classes"].items()}
        mat = {k: int(v) for k, v in d["material_classes"].items()}
        return cls(node_types=node_types, sem_classes=sem, material_classes=mat)


def _sample_polyline(polyline_voxel: np.ndarray, step_vox: float) -> np.ndarray:
    """Resample a voxel polyline at about step_vox spacing; returns [M, 3] float coordinates."""
    pts = np.asarray(polyline_voxel, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
        raise ValueError(f"polyline_voxel must be [N>=2, 3], got {pts.shape}")

    seg_vec = np.diff(pts, axis=0)                          # [N-1, 3]
    seg_len = np.linalg.norm(seg_vec, axis=1)               # [N-1]
    if (seg_len < 1e-12).any():
        keep = np.concatenate([[True], seg_len >= 1e-12])
        pts = pts[keep]
        seg_vec = np.diff(pts, axis=0)
        seg_len = np.linalg.norm(seg_vec, axis=1)

    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cum[-1]
    n_samp = max(int(np.ceil(total / step_vox)) + 1, 2)
    s = np.linspace(0.0, total, n_samp)
    seg_idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg_len) - 1)
    local = (s - cum[seg_idx]) / np.maximum(seg_len[seg_idx], 1e-12)
    samp = pts[seg_idx] + local[:, None] * seg_vec[seg_idx]
    return samp


def _draw_skeleton(skel: np.ndarray, polyline_voxel: np.ndarray, step_vox: float,
                   owner: np.ndarray | None, owner_id: int) -> None:
    """Burn a 1-voxel centerline into skel and write owner_id into owner."""
    samp = _sample_polyline(polyline_voxel, step_vox)
    idx = np.rint(samp).astype(np.int64)
    D, H, W = skel.shape
    keep = ((idx[:, 0] >= 0) & (idx[:, 0] < D) &
            (idx[:, 1] >= 0) & (idx[:, 1] < H) &
            (idx[:, 2] >= 0) & (idx[:, 2] < W))
    idx = idx[keep]
    if idx.size == 0:
        return
    skel[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    if owner is not None:
        owner[idx[:, 0], idx[:, 1], idx[:, 2]] = owner_id


@dataclass
class RasterConfig:
    centerline_blur_sigma_vox: float = 1.0
    junction_blur_sigma_vox:   float = 1.5
    polyline_sample_step_vox:  float = 0.5
    radius_inside_tube:        bool  = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RasterConfig":
        with open(path) as f:
            d = yaml.safe_load(f)
        lab = d.get("label", {})
        return cls(
            centerline_blur_sigma_vox=float(lab.get("centerline_blur_sigma_vox", 1.0)),
            junction_blur_sigma_vox=float(lab.get("junction_blur_sigma_vox", 1.5)),
            polyline_sample_step_vox=float(lab.get("polyline_sample_step_vox", 0.5)),
            radius_inside_tube=bool(lab.get("radius_inside_tube", False)),
        )


def instance_labels_from_skel(skel: np.ndarray, pipe_mask: np.ndarray
                              ) -> np.ndarray:
    """Strand instance ids from 3D connected components of the skeleton (-1 = background).

    Components rather than pipe ids: the arms of a real T/Y junction touch and form one strand,
    while pass-overs and near-misses at different depths stay separate. Labels are then spread
    from the nearest skeleton voxel to the whole pipe.
    """
    from scipy.ndimage import distance_transform_edt, label
    inst = np.full(skel.shape, -1, dtype=np.int32)
    if not skel.any():
        return inst
    comp, ncomp = label(skel, structure=np.ones((3, 3, 3), dtype=np.int32))
    if ncomp == 0:
        return inst
    _, (iz, iy, ix) = distance_transform_edt(~skel, return_indices=True)
    comp_full = comp[iz, iy, ix]                       # component id of the nearest skeleton voxel
    sel = pipe_mask & (comp_full > 0)
    inst[sel] = comp_full[sel] - 1                     # ids 1..N -> 0..N-1
    return inst


def rasterize_scene(scene: Scene, schema: Schema,
                    cfg: RasterConfig | None = None) -> dict[str, np.ndarray]:
    """Rasterize a Scene into the dense ground-truth fields."""
    cfg = cfg or RasterConfig()
    scene.validate()
    V = scene.volume
    D, H, W = V.D, V.H, V.W
    spacing = np.asarray(V.spacing, dtype=np.float64)
    # Distance fields assume near-isotropic spacing.
    if not np.allclose(spacing, spacing[0], rtol=1e-3):
        print(f"[rasterize] WARN: anisotropic spacing {spacing}; radius EDT "
              f"uses min(spacing)={spacing.min()}; results approximate.")
    iso_m = float(spacing.min())

    skel        = np.zeros((D, H, W), dtype=bool)
    pipe_owner  = np.full((D, H, W), -1, dtype=np.int32)   # nearest pipe id, -1 = none
    seg_owner   = np.full((D, H, W), -1, dtype=np.int32)   # polyline segment index per pipe
    radius_skel = np.zeros((D, H, W), dtype=np.float32)
    tangent_skel = np.zeros((3, D, H, W), dtype=np.float32)

    # 1. Burn the skeleton and write each pipe's attributes onto its voxels.
    for p in scene.pipes:
        poly_metric = np.asarray(p.centerline, dtype=np.float64)
        poly_vox    = V.world_to_voxel(poly_metric)
        samp_vox    = _sample_polyline(poly_vox, cfg.polyline_sample_step_vox)
        # tangent by forward difference, last one repeated
        d_samp = np.diff(samp_vox, axis=0)
        d_samp = np.vstack([d_samp, d_samp[-1:]])
        t_norm = np.linalg.norm(d_samp, axis=1, keepdims=True)
        d_samp = d_samp / np.maximum(t_norm, 1e-12)
        # drop samples outside the volume
        idx = np.rint(samp_vox).astype(np.int64)
        keep = ((idx[:, 0] >= 0) & (idx[:, 0] < D) &
                (idx[:, 1] >= 0) & (idx[:, 1] < H) &
                (idx[:, 2] >= 0) & (idx[:, 2] < W))
        idx, d_samp = idx[keep], d_samp[keep]
        if idx.size == 0:
            continue
        skel[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        pipe_owner[idx[:, 0], idx[:, 1], idx[:, 2]] = p.id
        radius_skel[idx[:, 0], idx[:, 1], idx[:, 2]] = float(p.radius)
        # repeated voxels are overwritten; rare and harmless
        for k in range(idx.shape[0]):
            tangent_skel[:, idx[k, 0], idx[k, 1], idx[k, 2]] = d_samp[k]

    # 2. Centerline heatmap L_gt: Gaussian blur of the skeleton.
    L_gt = gaussian_filter(skel.astype(np.float32), sigma=cfg.centerline_blur_sigma_vox)
    L_max = float(L_gt.max())
    if L_max > 1e-12:
        L_gt /= L_max

    # 3. Semantic mask S_gt (background/pipe/structure).
    # distance (voxels) to and index of the nearest skeleton voxel
    if skel.any():
        dist_vox, (iz_n, iy_n, ix_n) = distance_transform_edt(
            ~skel, sampling=(1.0, 1.0, 1.0), return_indices=True
        )
        dist_m = dist_vox * iso_m
        nearest_pipe = pipe_owner[iz_n, iy_n, ix_n]      # -1 where there is no skeleton
        pipe_radius_map = np.zeros(max(len(scene.pipes) + 1, 2), dtype=np.float32)
        for p in scene.pipes:
            pipe_radius_map[p.id] = float(p.radius)
        nearest_idx = np.where(nearest_pipe >= 0, nearest_pipe, 0)
        rad_at_voxel = pipe_radius_map[nearest_idx]
        pipe_mask = (dist_m <= rad_at_voxel) & (nearest_pipe >= 0)
    else:
        dist_m   = np.full((D, H, W), np.inf, dtype=np.float32)
        pipe_mask = np.zeros((D, H, W), dtype=bool)
        nearest_pipe = np.full((D, H, W), -1, dtype=np.int32)

    S_gt = np.full((D, H, W), schema.sem_classes["background"], dtype=np.int32)
    S_gt[pipe_mask] = schema.sem_classes["pipe"]

    # Structures: rasterize their AABB as 'structure' (no mesh support).
    for s in scene.structures:
        if s.aabb is None:
            continue
        (zl, yl, xl), (zh, yh, xh) = s.aabb
        izl, iyl, ixl = V.world_to_voxel([[zl, yl, xl]])[0]
        izh, iyh, ixh = V.world_to_voxel([[zh, yh, xh]])[0]
        zl_i, zh_i = sorted([int(np.floor(izl)), int(np.ceil(izh))])
        yl_i, yh_i = sorted([int(np.floor(iyl)), int(np.ceil(iyh))])
        xl_i, xh_i = sorted([int(np.floor(ixl)), int(np.ceil(ixh))])
        zl_i, yl_i, xl_i = max(0, zl_i), max(0, yl_i), max(0, xl_i)
        zh_i, yh_i, xh_i = min(D, zh_i), min(H, yh_i), min(W, xh_i)
        # pipes take priority over structures
        sel = (S_gt[zl_i:zh_i, yl_i:yh_i, xl_i:xh_i]
               == schema.sem_classes["background"])
        S_gt[zl_i:zh_i, yl_i:yh_i, xl_i:xh_i][sel] = schema.sem_classes["structure"]

    # 4. Radius and tangent fields.
    if cfg.radius_inside_tube and skel.any():
        # copy from the nearest skeleton voxel, inside pipes only
        R_gt = radius_skel[iz_n, iy_n, ix_n].astype(np.float32)
        R_gt[~pipe_mask] = 0.0
        T_gt = tangent_skel[:, iz_n, iy_n, ix_n].astype(np.float32)
        T_gt[:, ~pipe_mask] = 0.0
    else:
        R_gt = radius_skel.copy()
        T_gt = tangent_skel.copy()

    # 5. Junction heatmap and node type ids.
    J_gt   = np.zeros((D, H, W), dtype=np.float32)
    Jt_gt  = np.full((D, H, W), -1, dtype=np.int32)
    if scene.graph.nodes:
        node_kernel = np.zeros((D, H, W), dtype=np.float32)
        for n in scene.graph.nodes:
            iz, iy, ix = V.world_to_voxel([n.coord])[0]
            izi, iyi, ixi = int(round(iz)), int(round(iy)), int(round(ix))
            if not (0 <= izi < D and 0 <= iyi < H and 0 <= ixi < W):
                continue
            node_kernel[izi, iyi, ixi] = 1.0
            type_id = schema.node_types.get(n.type, -1)
            if type_id >= 0:
                Jt_gt[izi, iyi, ixi] = type_id
        J_gt = gaussian_filter(node_kernel, sigma=cfg.junction_blur_sigma_vox)
        m = float(J_gt.max())
        if m > 1e-12:
            J_gt /= m

    # 6. Material field M_gt.
    M_gt = np.zeros((D, H, W), dtype=np.int32)             # 0 = unknown
    if skel.any():
        pipe_mat_map = np.zeros(max(len(scene.pipes) + 1, 2), dtype=np.int32)
        for p in scene.pipes:
            pipe_mat_map[p.id] = schema.material_classes.get(p.material, 0)
        nearest_idx = np.where(nearest_pipe >= 0, nearest_pipe, 0)
        mat_at_voxel = pipe_mat_map[nearest_idx]
        M_gt[pipe_mask] = mat_at_voxel[pipe_mask]

    # 7. Strand instance labels: each pipe voxel gets its pipe id, background -1. Pipes that cross
    # in projection at different depths get different ids, so the embedding loss separates them.
    inst_gt = np.full((D, H, W), -1, dtype=np.int32)
    if skel.any():
        inst_gt[pipe_mask] = nearest_pipe[pipe_mask]

    return {
        "S_gt":    S_gt.astype(np.int32),
        "L_gt":    L_gt.astype(np.float32),
        "skel":    skel,
        "R_gt":    R_gt.astype(np.float32),
        "T_gt":    T_gt.astype(np.float32),
        "J_gt":    J_gt.astype(np.float32),
        "Jt_gt":   Jt_gt.astype(np.int32),
        "M_gt":    M_gt.astype(np.int32),
        "inst_gt": inst_gt.astype(np.int64),
        "pipe_owner": pipe_owner,
        "nearest_pipe": (nearest_pipe if skel.any()
                         else np.full((D, H, W), -1, dtype=np.int32)),
    }


def attach_edge_attributes(scene: Scene, schema: Schema) -> Scene:
    """Fill each edge's attrs (polyline, profiles, material, length) from its pipes, in order."""
    by_id = {p.id: p for p in scene.pipes}
    for e in scene.graph.edges:
        polyline: list[list[float]] = []
        radius_profile: list[float] = []
        material_seen: list[str] = []
        for pid in e.pipe_ids:
            if pid not in by_id:
                continue
            p = by_id[pid]
            polyline.extend(p.centerline)
            radius_profile.extend([float(p.radius)] * len(p.centerline))
            material_seen.append(p.material)
        if not polyline:
            continue
        arr = np.asarray(polyline, dtype=np.float64)
        seg = np.diff(arr, axis=0)
        length = float(np.linalg.norm(seg, axis=1).sum()) if len(seg) else 0.0
        # rough max curvature: turning angle per unit arc length
        curvature_max = 0.0
        if len(seg) >= 2:
            n = seg / np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-12)
            cos = np.clip((n[:-1] * n[1:]).sum(axis=1), -1.0, 1.0)
            ang = np.arccos(cos)
            sl  = np.linalg.norm(seg[:-1], axis=1) + np.linalg.norm(seg[1:], axis=1)
            curvature_max = float(np.max(ang / np.maximum(0.5 * sl, 1e-9)))
        # majority material along the edge
        from collections import Counter
        mat = Counter(material_seen).most_common(1)[0][0] if material_seen else "unknown"
        e.attrs.update({
            "polyline":      arr.tolist(),
            "radius_profile": radius_profile,
            "depth_profile":  arr[:, 0].tolist(),       # z is depth in meters
            "material":      mat,
            "length":        length,
            "curvature_max": curvature_max,
            "parallel_group": e.attrs.get("parallel_group", None),
        })
    return scene
