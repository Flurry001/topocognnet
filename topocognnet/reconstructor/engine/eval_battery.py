"""Patch-level metrics inside the patch core: centerline Correctness/Completeness/Quality at 3 cm,
clDice, APLS (5 cm node snapping, both directions) and junction F1, macro-averaged per sample.
Voxel-only models are skeletonized into graphs so every metric applies to them.

Usage:
    python -m topocognnet.reconstructor.engine.eval_battery \
        --splits configs/splits/eval1k.json --slice 0:8 --t-crop 656 \
        --model patch_reconstructor:<ckpt.pt> --model pr_inv:<ckpt.pt>:cscan \
        --occ-only patch_reconstructor,pr_inv --vox unet3d:<ckpt.pt> \
        --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from scipy.spatial import cKDTree

from ..data.rasterize import Schema, rasterize_scene
from ..data.scene_schema import Graph, Scene, Volume
from ..data.dataset import load_ascan
from ..models.multitask_unet import MultiTaskUNet, MultiTaskUNetConfig
from ..models.heads import activate
from .visualize_graph import (ExtractConfig, _bpa_zyx, _edge_polyline, _gt_graph,
                              _node_pos, _polys_from_edges, centerline_pr,
                              predict_scene)

VOX = 0.005
CORE = np.array([0.24, 0.32, 0.32])          # (z,y,x) in m


def _pts(polys, step=0.005):
    """Polylines -> evenly sampled points (N,3) inside the core."""
    out = []
    for p in polys:
        p = np.asarray(p, float)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        for i, L in enumerate(seg):
            n = max(int(L / step), 1)
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            out.append(p[i] + t * (p[i + 1] - p[i]))
    if not out:
        return np.zeros((0, 3))
    P = np.concatenate(out)
    m = ((P >= 0) & (P <= CORE)).all(1)
    return P[m]


def _vox_idx(P):
    """Points -> voxel indices clipped to (48,64,64)."""
    idx = np.clip((P / VOX).astype(int), 0, [47, 63, 63])
    return idx


def ccq(pred_polys, gt_polys, tol=0.03):
    pr = centerline_pr(pred_polys, gt_polys, tol=tol)
    p, r = pr["prec"], pr["rec"]
    n_p, n_g = pr["n_pred"], pr["n_gt"]
    if not np.isfinite(p) or not np.isfinite(r):
        return {"corr": p, "comp": r, "quality": float("nan")}
    tp = p * n_p
    q = tp / max(n_p + (1.0 - r) * n_g, 1e-9)
    return {"corr": p, "comp": r, "quality": q}


def cldice_graph(pred_polys, pred_mask, gt_polys, gt_mask):
    """clDice for graph models: skeleton = polyline points, mask = radius-inflated pipes."""
    P, G = _pts(pred_polys), _pts(gt_polys)
    if len(P) == 0 or len(G) == 0:
        return float("nan") if len(G) == 0 else 0.0
    ip, ig = _vox_idx(P), _vox_idx(G)
    tprec = float(gt_mask[ip[:, 0], ip[:, 1], ip[:, 2]].mean())
    tsens = float(pred_mask[ig[:, 0], ig[:, 1], ig[:, 2]].mean())
    return 2 * tprec * tsens / max(tprec + tsens, 1e-9)


def cldice_voxel(pred_mask, gt_polys, gt_mask):
    """clDice for voxel models: the predicted skeleton comes from skeletonize."""
    from skimage.morphology import skeletonize   # handles 3D in recent skimage
    G = _pts(gt_polys)
    sk = skeletonize(pred_mask.astype(np.uint8)) > 0
    if sk.sum() == 0 or len(G) == 0:
        return float("nan") if len(G) == 0 else 0.0
    zz, yy, xx = np.where(sk)
    tprec = float(gt_mask[zz, yy, xx].mean())
    ig = _vox_idx(G)
    tsens = float(pred_mask[ig[:, 0], ig[:, 1], ig[:, 2]].mean())
    return 2 * tprec * tsens / max(tprec + tsens, 1e-9)


def dice(a, b):
    i = float((a & b).sum())
    return 2 * i / max(float(a.sum() + b.sum()), 1.0)


def _edge_uv(e):
    if isinstance(e, dict):
        for ku, kv in (("u", "v"), ("source", "target"), ("src", "dst")):
            if ku in e and kv in e:
                return e[ku], e[kv]
        raise KeyError(f"edge keys={list(e)[:6]}")
    return e.u, e.v


def _nx_graph(nodes, edges, get_pos):
    """(nodes, edges, position getter) -> nx.Graph weighted by polyline length."""
    pos = {}
    for n in nodes:
        nid = n["id"] if isinstance(n, dict) else n.id
        pos[nid] = np.asarray(get_pos(n), float)
    g = nx.Graph()
    for nid, p in pos.items():
        g.add_node(nid, pos=p)
    for e in edges:
        u, v = _edge_uv(e)
        if u not in pos or v not in pos:
            continue
        poly = _edge_polyline(e, {k: tuple(v_) for k, v_ in pos.items()})
        if poly is not None and len(poly) >= 2:
            L = float(np.linalg.norm(np.diff(np.asarray(poly, float), axis=0),
                                     axis=1).sum())
        else:
            L = float(np.linalg.norm(pos[u] - pos[v]))
        w = min(g.get_edge_data(u, v, {}).get("weight", np.inf), L)
        g.add_edge(u, v, weight=w)
    return g


def _apls_dir(ga, gb, snap=0.05):
    """Score all connected node pairs of graph A against paths in graph B; returns (penalty sum, pair count)."""
    ids_a = list(ga.nodes)
    if len(ids_a) < 2:
        return 0.0, 0
    pos_b = {n: gb.nodes[n]["pos"] for n in gb.nodes}
    if pos_b:
        keys_b = list(pos_b)
        tree_b = cKDTree(np.stack([pos_b[k] for k in keys_b]))
    else:
        tree_b = None
    snap_map = {}
    for n in ids_a:
        if tree_b is None:
            snap_map[n] = None; continue
        d, j = tree_b.query(ga.nodes[n]["pos"])
        snap_map[n] = keys_b[j] if d <= snap else None
    lengths_a = dict(nx.all_pairs_dijkstra_path_length(ga, weight="weight"))
    tot, cnt = 0.0, 0
    for i, a in enumerate(ids_a):
        for b in ids_a[i + 1:]:
            La = lengths_a.get(a, {}).get(b)
            if La is None or La <= 1e-9:
                continue
            cnt += 1
            a2, b2 = snap_map[a], snap_map[b]
            if a2 is None or b2 is None:
                tot += 1.0; continue
            try:
                Lb = nx.shortest_path_length(gb, a2, b2, weight="weight")
            except nx.NetworkXNoPath:
                tot += 1.0; continue
            tot += min(1.0, abs(La - Lb) / La)
    return tot, cnt


def apls(gt_nodes, gt_edges, gt_pos_fn, pr_nodes, pr_edges, pr_pos_fn, snap=0.05):
    ga = _nx_graph(gt_nodes, gt_edges, gt_pos_fn)
    gb = _nx_graph(pr_nodes, pr_edges, pr_pos_fn)
    t1, c1 = _apls_dir(ga, gb, snap)
    t2, c2 = _apls_dir(gb, ga, snap)
    if c1 + c2 == 0:
        return float("nan")
    return 1.0 - (t1 + t2) / (c1 + c2)


def skeleton_graph(mask: np.ndarray):
    """Occupancy mask -> skeletonize -> light 26-connected centerline graph.

    Clusters of voxels with degree >= 3 become junctions and degree-1 voxels endpoints;
    degree-2 chains become polyline edges. End spurs shorter than 2 cm are pruned.
    """
    from types import SimpleNamespace
    from skimage.morphology import skeletonize
    sk = skeletonize(mask.astype(np.uint8)) > 0
    vox = set(map(tuple, np.argwhere(sk)))
    if not vox:
        return [], []
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1)
            for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    nbrs = {v: [w for w in ((v[0]+o[0], v[1]+o[1], v[2]+o[2]) for o in offs)
                if w in vox] for v in vox}
    deg = {v: len(n) for v, n in nbrs.items()}
    node_vox = {v for v, d in deg.items() if d != 2}
    # a pure loop has no node voxel, so pick one
    seen_c: set = set()
    for v in vox:
        if v in seen_c:
            continue
        comp, stack = [], [v]
        while stack:
            u = stack.pop()
            if u in seen_c:
                continue
            seen_c.add(u); comp.append(u)
            stack.extend(w for w in nbrs[u] if w not in seen_c)
        if not any(u in node_vox for u in comp):
            node_vox.add(comp[0])
    # cluster adjacent node voxels
    cluster_of, clusters = {}, []
    for v in sorted(node_vox):
        if v in cluster_of:
            continue
        cid = len(clusters)
        members, stack = [], [v]
        while stack:
            u = stack.pop()
            if u in cluster_of or u not in node_vox:
                continue
            cluster_of[u] = cid; members.append(u)
            stack.extend(w for w in nbrs[u] if w in node_vox)
        clusters.append(members)
    C = lambda v: ((v[0]+.5)*VOX, (v[1]+.5)*VOX, (v[2]+.5)*VOX)
    # edges: degree-2 chains between node clusters, or direct neighbors
    edges, seen_e = [], set()
    for v in cluster_of:
        for w in nbrs[v]:
            if w in cluster_of:
                key = frozenset((v, w))
                if key in seen_e or cluster_of[w] == cluster_of[v]:
                    continue
                seen_e.add(key)
                edges.append({"u": cluster_of[v], "v": cluster_of[w],
                              "polyline": [C(v), C(w)]})
            else:
                poly, prev, cur = [v, w], v, w
                while cur not in cluster_of:
                    nxt = [u for u in nbrs[cur] if u != prev]
                    if len(nxt) != 1:
                        break
                    prev, cur = cur, nxt[0]; poly.append(cur)
                if cur not in cluster_of:
                    continue
                key = frozenset((poly[1], poly[-2]))
                if key in seen_e:
                    continue
                seen_e.add(key)
                edges.append({"u": cluster_of[v], "v": cluster_of[cur],
                              "polyline": [C(p) for p in poly]})
    # Voxel skeletons staircase along diagonal pipes: 3-point smoothing, then RDP (8 mm).
    # Endpoints stay fixed, so the topology is unchanged.
    def _rdp(pts, eps=0.008):
        import numpy as _np
        P = _np.asarray(pts, float)
        if len(P) < 3:
            return P
        keep = [0, len(P) - 1]
        stack = [(0, len(P) - 1)]
        while stack:
            i, j = stack.pop()
            if j <= i + 1:
                continue
            seg = P[j] - P[i]
            L = _np.linalg.norm(seg)
            if L < 1e-9:
                d = _np.linalg.norm(P[i + 1:j] - P[i], axis=1)
            else:
                t = ((P[i + 1:j] - P[i]) @ seg) / (L * L)
                proj = P[i][None] + _np.clip(t, 0, 1)[:, None] * seg[None]
                d = _np.linalg.norm(P[i + 1:j] - proj, axis=1)
            k = int(_np.argmax(d))
            if d[k] > eps:
                m = i + 1 + k
                keep.append(m); stack += [(i, m), (m, j)]
        keep = sorted(set(keep))
        return P[keep]

    def _smooth(pts):
        import numpy as _np
        P = _np.asarray(pts, float)
        if len(P) < 3:
            return P
        Q = P.copy()
        Q[1:-1] = (P[:-2] + P[1:-1] + P[2:]) / 3.0
        return Q

    for e in edges:
        e["polyline"] = [list(q) for q in _rdp(_smooth(e["polyline"]))]

    # prune end spurs shorter than 2 cm
    def elen(e):
        p = np.asarray(e["polyline"], float)
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    ndeg: dict[int, int] = {}
    for e in edges:
        ndeg[e["u"]] = ndeg.get(e["u"], 0) + 1
        ndeg[e["v"]] = ndeg.get(e["v"], 0) + 1
    edges = [e for e in edges
             if not (elen(e) < 0.02 and (ndeg[e["u"]] == 1 or ndeg[e["v"]] == 1)
                     and e["u"] != e["v"])]
    used = {e["u"] for e in edges} | {e["v"] for e in edges}
    nodes = []
    for cid, members in enumerate(clusters):
        if cid not in used:
            continue
        cc = np.mean([C(v) for v in members], axis=0)
        kind = ("junction" if any(deg[v] >= 3 for v in members) else "endpoint")
        nodes.append(SimpleNamespace(id=cid, coord=tuple(float(x) for x in cc),
                                     type=kind))
    return nodes, edges


def _junction_coords(nodes, edges, get_pos):
    """Positions of nodes with degree >= 3 (node labels differ between GT and predictions)."""
    deg: dict = {}
    for e in edges:
        u, v = _edge_uv(e)
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1
    out = []
    for n in nodes:
        nid = n["id"] if isinstance(n, dict) else n.id
        if deg.get(nid, 0) >= 3:
            out.append(get_pos(n))
    return np.array(out, float).reshape(-1, 3)


def junction_prf(gt_nodes, gt_edges, pr_nodes, pr_edges, tol=0.03,
                 pr_pos=None):
    """Return (tp, fp, fn), summed over samples since many patches have no junction."""
    G = _junction_coords(gt_nodes, gt_edges, _node_pos)
    P = _junction_coords(pr_nodes, pr_edges,
                         pr_pos or (lambda n: tuple(n.coord)))
    if len(G) == 0 and len(P) == 0:
        return 0, 0, 0
    if len(G) == 0:
        return 0, len(P), 0
    if len(P) == 0:
        return 0, 0, len(G)
    used = set(); tp = 0
    for gi in range(len(G)):                      # greedy one-to-one
        d = np.linalg.norm(P - G[gi], axis=1)
        for j in np.argsort(d):
            if d[j] > tol:
                break
            if j not in used:
                used.add(int(j)); tp += 1; break
    return tp, len(P) - tp, len(G) - tp


def _inflate(scene, V, schema):
    if not scene.pipes:
        return np.zeros((48, 64, 64), bool)
    sc = Scene(volume=V, pipes=scene.pipes, graph=Graph())
    return rasterize_scene(sc, schema)["S_gt"] == schema.sem_classes["pipe"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--slice", default=None,
                    help="k:m -> use test[k::m] for sharding (overrides --n)")
    ap.add_argument("--t-crop", type=int, default=656)
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--model", action="append", default=[],
                    help="name:ckpt[:bpa|cscan] graph model (MultiTaskUNet)")
    ap.add_argument("--invnet", default=None, help="name:ckpt voxel-only 3DInvNet")
    ap.add_argument("--occ-only", default="",
                    help="comma-separated --model names that use only the occupancy head S: P(pipe)>0.5 -> skeleton_graph, as for the voxel baselines. Used for the head ablation, so models without the other heads are scored fairly")
    ap.add_argument("--vox", action="append", default=[],
                    help="name:ckpt voxel or 2D baseline (vox_zoo or dmrf; arch and input are read from the checkpoint)")
    ap.add_argument("--bpa-raw", type=float, default=None,
                    help="threshold in (0,1): score classic BPA itself (bpa/max > threshold -> skeleton), a baseline without learning")
    ap.add_argument("--schema", type=Path,
                    default=Path("topocognnet/reconstructor/configs/schema.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    schema = Schema.load(args.schema)
    V = Volume(shape=[48, 64, 64], spacing=[VOX] * 3, origin=[0.0] * 3)
    ecfg = ExtractConfig()

    models = []
    for spec in args.model:
        parts = spec.split(":")
        name, ck_path = parts[0], parts[1]
        bpa_mode = parts[2] if len(parts) > 2 else None   # "bpa" = classic BPA image, "cscan" = raw time-domain cube
        use_bpa = bpa_mode in ("bpa", "cscan")
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        m = MultiTaskUNet(MultiTaskUNetConfig(**ck["cfg"]["model"])).to(device).eval()
        m.load_state_dict(ck["model"])
        models.append((name, m, bpa_mode))
    occ_only = {t.strip() for t in args.occ_only.split(",") if t.strip()}
    unknown = occ_only - {nm for nm, _, _ in models}
    assert not unknown, f"--occ-only names not among --model: {sorted(unknown)}"

    def occ_mask(m, ascan, feed):
        """Occupancy head only: voxel mask P(pipe) > 0.5, shape (48,64,64)."""
        x = torch.from_numpy(ascan).unsqueeze(0).float().to(device)
        with torch.no_grad():
            if getattr(m.cfg, "use_bpa", False) and feed is not None:
                feat = m.backbone(x, torch.from_numpy(feed).unsqueeze(0).float().to(device))
            else:
                feat = m.backbone(x)
            a = activate(m.heads(feat))
        return (a["S"][0, schema.sem_classes.get("pipe", 1)] > 0.5).cpu().numpy()

    vox_models = []
    if args.vox:
        from topocognnet.baselines.vox_zoo.models import PAD64, build as vbuild, crop48, pad64
        for spec in args.vox:
            name, ck_path = spec.split(":")
            ck = torch.load(ck_path, map_location=device, weights_only=False)
            arch = ck["arch"]
            mode = ck.get("input") or ("bscan" if arch in ("dmrf2d", "unet2d")
                                       else "bpa")
            if arch == "dmrf2d":
                from topocognnet.baselines.dmrf_unet.model import DMRFUNet2D
                m = DMRFUNet2D()
            elif arch == "unet2d":
                from monai.networks.nets import BasicUNet

                class _U2(torch.nn.Module):     # same state-dict keys as the dmrf trainer
                    def __init__(self):
                        super().__init__()
                        self.net = BasicUNet(spatial_dims=2, in_channels=1,
                                             out_channels=1,
                                             features=(32, 64, 128, 256, 512, 32))

                    def forward(self, x):
                        return torch.nn.functional.interpolate(
                            self.net(x), size=(48, 64), mode="bilinear",
                            align_corners=False)
                m = _U2()
            else:
                m = vbuild(arch)
            m.load_state_dict(ck["model"]); m.to(device).eval()
            vox_models.append((name, m, arch, mode))

    def vox_occ(m, arch, mode, d, ascan):
        """Voxel or 2D baseline -> occupancy mask (48,64,64)."""
        F = torch.nn.functional
        with torch.no_grad():
            if mode == "bpa":
                x = torch.from_numpy(np.load(d / "dense" / "bpa.npy")
                                     .astype(np.float32))[None, None].to(device)
            elif mode == "cscan":
                t = torch.from_numpy(np.ascontiguousarray(ascan[0])).float()
                t = t / t.abs().max().clamp_min(1e-6)
                t = t.permute(2, 0, 1)[None, None].to(device)
                x = F.interpolate(t, size=(48, 64, 64), mode="trilinear",
                                  align_corners=False)
            else:                                   # bscan: per-row slices resized back to a volume
                a = torch.from_numpy(np.ascontiguousarray(ascan[0])).float()
                a = a / a.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                a = a.permute(0, 2, 1)[:, None].to(device)      # (16,1,T,16)
                a = F.interpolate(a, size=(128, 128), mode="bilinear",
                                  align_corners=False)
                sl = torch.sigmoid(m(a)).reshape(16, 48, 64)
                v = sl.permute(1, 0, 2)[None, None]
                v = F.interpolate(v, size=(48, 64, 64), mode="trilinear",
                                  align_corners=True)[0, 0]
                return (v > 0.5).cpu().numpy()
            logit = m(pad64(x)) if arch in PAD64 else m(x)
            if arch in PAD64:
                logit = crop48(logit)
            return (torch.sigmoid(logit)[0, 0] > 0.5).cpu().numpy()

    inv = None
    if args.invnet:
        name, ck_path = args.invnet.split(":")
        from topocognnet.baselines.invnet3d.model import InvNet3D
        inv = InvNet3D().to(device).eval()
        sd = torch.load(ck_path, map_location=device, weights_only=False)
        inv.load_state_dict(sd["model"] if "model" in sd else sd)
        inv_name = name

    _test = json.loads(args.splits.read_text())["test"]
    if args.slice:
        k, m = (int(v) for v in args.slice.split(":"))
        _test = _test[k::m]
    else:
        _test = _test[:args.n]
    test_dirs = [Path(p) for p in _test]
    acc: dict[str, dict] = {}

    def tier_of(d: Path) -> str:
        n = d.parent.name
        if n.startswith("_pool_"):          # pool link folder such as _pool_env4
            n = n[len("_pool_"):]
        elif n == "patches":                # patch of a map: data/maps/map_env4_000/patches/p00_01
            n = d.parent.parent.name[len("map_"):]
        return {"env1": "light", "env2": "medium", "env3": "heavy",
                "env4": "xheavy"}.get(n[:4], n)

    def bucket(name):
        return acc.setdefault(name, {"quality": [], "corr": [], "comp": [],
                                     "cldice": [], "apls": [], "dice": [],
                                     "tier": [], "j": {}})

    for k, d in enumerate(test_dirs):
        ascan = load_ascan(d / "physics" / "scan.h5", args.t_crop)
        gt_nodes, gt_edges = _gt_graph(d)
        gt_pos = {n["id"]: _node_pos(n) for n in gt_nodes}
        gt_polys = _polys_from_edges(gt_edges, gt_pos)
        gt_mask = np.load(d / "dense" / "labels.npz")["S_gt"] == 1
        bpa = None
        cscan_cube = None
        for name, m, bpa_mode in models:
            feed = None
            if bpa_mode == "bpa":
                if bpa is None:
                    bpa = _bpa_zyx(d)[None]    # (1,48,64,64); predict_scene adds the batch dim
                feed = bpa
            elif bpa_mode == "cscan":
                if cscan_cube is None:
                    import torch.nn.functional as _F
                    t = torch.from_numpy(np.ascontiguousarray(ascan[0])).float()
                    t = t / t.abs().max().clamp_min(1e-6)
                    cscan_cube = _F.interpolate(
                        t.permute(2, 0, 1)[None, None], size=(48, 64, 64),
                        mode="trilinear", align_corners=False)[0].numpy()
                feed = cscan_cube
            if name in occ_only:                 # scored like the voxel baselines
                mask = occ_mask(m, ascan, feed)
                nodes_s, edges_s = skeleton_graph(mask)
                pos_s = {n.id: tuple(n.coord) for n in nodes_s}
                polys_s = _polys_from_edges(edges_s, pos_s)
                B = bucket(name)
                c = ccq(polys_s, gt_polys, args.tol)
                for kk in ("quality", "corr", "comp"):
                    B[kk].append(c[kk])
                B["cldice"].append(cldice_voxel(mask, gt_polys, gt_mask))
                B["dice"].append(dice(mask, gt_mask))
                B["apls"].append(apls(gt_nodes, gt_edges, _node_pos,
                                      nodes_s, edges_s, lambda n: tuple(n.coord)))
                B["tier"].append(tier_of(d))
                tp, fp, fn = junction_prf(gt_nodes, gt_edges, nodes_s, edges_s,
                                          args.tol)
                j = B["j"].setdefault(tier_of(d), [0, 0, 0])
                j[0] += tp; j[1] += fp; j[2] += fn
                continue
            scene = predict_scene(m, ascan, V, schema, device,
                                  bpa=feed, cfg=ecfg,
                                  return_dense=False)
            pos = {n.id: tuple(n.coord) for n in scene.graph.nodes}
            polys = _polys_from_edges(scene.graph.edges, pos)
            mask = _inflate(scene, V, schema)
            B = bucket(name)
            c = ccq(polys, gt_polys, args.tol)
            for kk in ("quality", "corr", "comp"):
                B[kk].append(c[kk])
            B["cldice"].append(cldice_graph(polys, mask, gt_polys, gt_mask))
            B["dice"].append(dice(mask, gt_mask))
            B["apls"].append(apls(gt_nodes, gt_edges, _node_pos,
                                  scene.graph.nodes, scene.graph.edges,
                                  lambda n: tuple(n.coord)))
            B["tier"].append(tier_of(d))
            tp, fp, fn = junction_prf(gt_nodes, gt_edges, scene.graph.nodes,
                                      scene.graph.edges, args.tol)
            j = B["j"].setdefault(tier_of(d), [0, 0, 0])
            j[0] += tp; j[1] += fp; j[2] += fn
        if args.bpa_raw is not None:
            braw0 = np.load(d / "dense" / "bpa.npy").astype(np.float32)
            braw0[:6] = 0.0                       # blank the top 3 cm
            mask = braw0 / max(float(braw0.max()), 1e-9) > args.bpa_raw
            nodes_s, edges_s = skeleton_graph(mask)
            pos_s = {n.id: tuple(n.coord) for n in nodes_s}
            polys_s = _polys_from_edges(edges_s, pos_s)
            B = bucket("bpa_raw")
            c = ccq(polys_s, gt_polys, args.tol)
            for kk in ("quality", "corr", "comp"):
                B[kk].append(c[kk])
            B["cldice"].append(cldice_voxel(mask, gt_polys, gt_mask))
            B["dice"].append(dice(mask, gt_mask))
            B["apls"].append(apls(gt_nodes, gt_edges, _node_pos,
                                  nodes_s, edges_s, lambda n: tuple(n.coord)))
            B["tier"].append(tier_of(d))
            tp, fp, fn = junction_prf(gt_nodes, gt_edges, nodes_s, edges_s,
                                      args.tol)
            j = B["j"].setdefault(tier_of(d), [0, 0, 0])
            j[0] += tp; j[1] += fp; j[2] += fn
        for vname, vm, varch, vmode in vox_models:
            mask = vox_occ(vm, varch, vmode, d, ascan)
            nodes_s, edges_s = skeleton_graph(mask)
            pos_s = {n.id: tuple(n.coord) for n in nodes_s}
            polys_s = _polys_from_edges(edges_s, pos_s)
            B = bucket(vname)
            c = ccq(polys_s, gt_polys, args.tol)
            for kk in ("quality", "corr", "comp"):
                B[kk].append(c[kk])
            B["cldice"].append(cldice_voxel(mask, gt_polys, gt_mask))
            B["dice"].append(dice(mask, gt_mask))
            B["apls"].append(apls(gt_nodes, gt_edges, _node_pos,
                                  nodes_s, edges_s, lambda n: tuple(n.coord)))
            B["tier"].append(tier_of(d))
            tp, fp, fn = junction_prf(gt_nodes, gt_edges, nodes_s, edges_s,
                                      args.tol)
            j = B["j"].setdefault(tier_of(d), [0, 0, 0])
            j[0] += tp; j[1] += fp; j[2] += fn
        if inv is not None:
            braw = _bpa_zyx(d)
            with torch.no_grad():
                occ = inv(torch.from_numpy(braw)[None, None].float().to(device)
                          )[0, 0].cpu().numpy()
            mask = occ > 0.5
            nodes_s, edges_s = skeleton_graph(mask)
            pos_s = {n.id: tuple(n.coord) for n in nodes_s}
            polys_s = _polys_from_edges(edges_s, pos_s)
            B = bucket(inv_name)
            c = ccq(polys_s, gt_polys, args.tol)
            for kk in ("quality", "corr", "comp"):
                B[kk].append(c[kk])
            B["cldice"].append(cldice_voxel(mask, gt_polys, gt_mask))
            B["dice"].append(dice(mask, gt_mask))
            B["apls"].append(apls(gt_nodes, gt_edges, _node_pos,
                                  nodes_s, edges_s, lambda n: tuple(n.coord)))
            B["tier"].append(tier_of(d))
            tp, fp, fn = junction_prf(gt_nodes, gt_edges, nodes_s, edges_s,
                                      args.tol)
            j = B["j"].setdefault(tier_of(d), [0, 0, 0])
            j[0] += tp; j[1] += fp; j[2] += fn
        print(f"[{k+1}/{len(test_dirs)}] {d.name}", flush=True)

    # overall table plus one table per tier
    def summarize(B, sel):
        idx = [i for i, t in enumerate(B["tier"]) if sel(t)]
        out = {}
        for key in ("quality", "corr", "comp", "cldice", "apls", "dice"):
            v = [B[key][i] for i in idx
                 if i < len(B[key]) and np.isfinite(B[key][i])]
            out[key] = float(np.mean(v)) if v else float("nan")
        jt = sum(B["j"][t][0] for t in B["j"] if sel(t))
        jf = sum(B["j"][t][1] for t in B["j"] if sel(t))
        jn = sum(B["j"][t][2] for t in B["j"] if sel(t))
        jp, jr = jt / max(jt + jf, 1), jt / max(jt + jn, 1)
        out["junc_f1"] = (2 * jp * jr / max(jp + jr, 1e-9)
                          if (jt + jf + jn) else float("nan"))
        out["n"] = len(idx)
        return out

    def table(title, sel):
        hdr = (f"### {title}\n| model | Quality@3cm | Corr | Comp | clDice "
               "| APLS | junc F1 | Dice (ref.) | n |\n|---|---|---|---|---|---|---|---|---|\n")
        lines = []
        for name, B in acc.items():
            r = summarize(B, sel)
            if r["n"] == 0:
                continue
            def f(k):
                return f"{r[k]:.3f}" if np.isfinite(r[k]) else "-"
            lines.append(f"| {name} | {f('quality')} | {f('corr')} | {f('comp')} "
                         f"| {f('cldice')} | {f('apls')} | {f('junc_f1')} "
                         f"| {f('dice')} | {r['n']} |")
        return hdr + "\n".join(lines) + "\n"

    args.out.mkdir(parents=True, exist_ok=True)
    tiers = sorted({t for B in acc.values() for t in B["tier"]},
                   key=lambda t: {"light": 0, "medium": 1, "heavy": 2}.get(t, 9))
    md = table("ALL", lambda t: True)
    for tr in tiers:
        md += "\n" + table(tr, lambda t, _tr=tr: t == _tr)
    dump = {name: {"tier": B["tier"], "quality": B["quality"], "apls": B["apls"],
                   "cldice": B["cldice"], "dice": B["dice"], "j": B["j"]}
            for name, B in acc.items()}
    (args.out / "metrics.json").write_text(json.dumps(dump, indent=1))
    (args.out / "metrics.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
