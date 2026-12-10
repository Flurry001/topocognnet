"""Graph Refiner completion stage (BEV U-Net) inference: fused skeleton graph -> BEV refinement
-> 5 mm skeleton graph written per map in the evaluation format.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .bev import (CH_BND_TOPO, CH_CONF, CH_CONF_LEAN, CH_END_TOPO, CH_ILL_TOPO, CH_PLOW,
                  CH_PLOW_LEAN, IN_CH, IN_CH_LEAN, IN_CH_TOPO, IN_CH_V1, IN_CH_V2, NL, NZ,
                  OUT_CH, OUT_CH_V2, VOXL, _densify, _idx, graph_polys, rasterize_bev_input,
                  survey_field)

SW_ATTR = Path(os.environ.get("SW_ATTR_DIR", "runs/sw/reconstructor/train/attr"))   # skeleton graphs with edge attributes
SW_PLAIN = Path(os.environ.get("SW_OCC_DIR", "runs/sw/reconstructor/train/occ"))
SW_EXTRA = Path(os.environ.get("SW_EXTRA_DIR", "runs/sw/reconstructor/train/extra"))  # radius field (48,832,832) fp16, 5 mm voxels


def _load_R(M):
    f = SW_EXTRA / f"{M}_topofield_extra.npz"
    if not f.exists():
        return None
    return np.load(f)["R"][:, :NL, :NL].astype(np.float32)


def _deg1(edges):
    deg = {}
    for e in edges:
        deg[e["u"]] = deg.get(e["u"], 0) + 1; deg[e["v"]] = deg.get(e["v"], 0) + 1
    return sum(1 for d in deg.values() if d == 1)


def iterate_graph(g_in, cl, nodes, edges, R=None, min_len=0.03, pad=3, lean=False, topo=False):
    """One inference iteration: output segments not covered by the input graph become new edges.

    A run of uncovered points (extended by pad points on each side) of length >= min_len is added
    with confidence = mean cl along it and radius from R (else the nearest input edge).
    Returns (new graph, number of new edges, new length in m)."""
    from scipy.ndimage import binary_dilation
    x_in = rasterize_bev_input(g_in, lean=lean, topo=topo)   # only [:NZ] is used, same in every layout
    cov = binary_dilation(x_in[:NZ] > 0.5, structure=np.ones((3, 5, 5), bool))
    in_polys = [(pl, r) for pl, r, _, _ in graph_polys(g_in)]
    in_pts = np.concatenate([pl for pl, _ in in_polys]) if in_polys else np.zeros((0, 3))
    in_r = np.concatenate([[r] * len(pl) for pl, r in in_polys]) if in_polys else np.zeros(0)
    jpos = np.asarray([n.coord for n in nodes if n.type == "junction"]).reshape(-1, 3)
    g = {"nodes": [dict(n) for n in g_in.get("nodes", [])],
         "edges": [dict(e) for e in g_in.get("edges", [])]}
    nid = max([int(n["id"]) for n in g["nodes"]] + [-1]) + 1
    eid = max([int(e["id"]) for e in g["edges"] if str(e.get("id", "")).lstrip("-").isdigit()] + [-1]) + 1
    n_new, L_new = 0, 0.0
    for e in edges:
        pl = np.asarray(e["polyline"], float)
        if len(pl) < 2:
            continue
        dp = _densify(pl, 0.005); z, iy, ix = _idx(dp)
        new = ~cov[z, iy, ix]
        k = 0
        while k < len(dp):
            if not new[k]:
                k += 1; continue
            j = k
            while j < len(dp) and new[j]:
                j += 1
            a, b = max(0, k - pad), min(len(dp), j + pad)
            seg = dp[a:b]
            L = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum())
            if L >= min_len and len(seg) >= 2:
                zs, ys, xs = _idx(seg)
                pr = np.max([cl[np.clip(zs + dz, 0, NZ - 1), ys, xs] for dz in (-1, 0, 1)], 0)
                if R is not None:
                    rz = np.clip((seg[:, 0] / 0.005).astype(int), 0, R.shape[0] - 1)
                    rad = R[rz, ys, xs]
                else:
                    rad = np.zeros(len(seg), np.float32)
                if (rad <= 0).any():
                    if len(in_pts):
                        d = np.linalg.norm(in_pts[None] - seg[:, None], axis=2)
                        fill = in_r[np.argmin(d, axis=1)]
                    else:
                        fill = np.full(len(seg), 0.02)
                    rad = np.where(rad > 0, rad, fill)
                # subsample polyline vertices to 2 cm
                step = max(1, int(0.02 / 0.005))
                keep = list(range(0, len(seg) - 1, step)) + [len(seg) - 1]
                P = seg[keep]; rp = rad[keep]
                ends = []
                for q in (P[0], P[-1]):
                    near_j = len(jpos) and np.linalg.norm(jpos - q, axis=1).min() < 0.02
                    kind = "junction" if near_j else "endpoint"
                    g["nodes"].append({"id": nid, "pos": [float(v) for v in q], "node_kind": kind})
                    ends.append(nid); nid += 1
                g["edges"].append({"id": eid, "u": ends[0], "v": ends[1], "exists": True,
                                   "polyline": [[float(v) for v in q] for q in P],
                                   "radius_profile": [float(v) for v in rp],
                                   "depth_profile": [float(q[0]) for q in P],
                                   "length": L, "confidence": float(np.mean(pr)),
                                   "p_low": float(np.percentile(pr, 10)), "iter_added": True})
                eid += 1; n_new += 1; L_new += L
            k = j
    return g, n_new, L_new


def _dilate_for_skeleton(mask, mode="auto"):
    """Dilate a mask before 3D thinning (thin masks lose edges, wide ones merge depth layers).

    auto: measure the median top-view stroke width w and dilate laterally to about 5 px."""
    import numpy as np
    from scipy.ndimage import binary_dilation, distance_transform_edt
    from skimage.morphology import skeletonize
    if mode != "auto":
        k = int(mode)
        return binary_dilation(mask, iterations=k) if k > 0 else mask
    plane = mask.any(0)
    if not plane.any():
        return mask
    sk = skeletonize(plane)
    w = 2.0 * np.median(distance_transform_edt(plane)[sk]) if sk.any() else 1.0
    k = int(np.clip(np.ceil((5.0 - w) / 2.0), 0, 2))
    _dilate_for_skeleton.last = (float(w), k)
    if k == 0:
        return mask
    return binary_dilation(mask, structure=np.ones((1, 3, 3), bool), iterations=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--field", action="store_true", help="base layout plus field channels")
    ap.add_argument("--attr", action="store_true",
                    help="add confidence/p_low input planes (IN_CH=NZ+6)")
    ap.add_argument("--lean", action="store_true",
                    help="lean input layout (IN_CH_LEAN=NZ+3=27) without the radius/tangent planes; "
                         "confidence is kept (channel CH_CONF_LEAN). Implies --attr")
    ap.add_argument("--topo", action="store_true",
                    help="topology layout (IN_CH_TOPO=30): lean 27 channels + 3 topology planes "
                         "(27 endpoint proximity, 28 distance to border, 29 illegal endpoint proximity). Implies --lean/--attr")
    ap.add_argument("--sw", type=Path, default=None,
                    help=f"sliding-window graph dir; default {SW_ATTR}, falls back to {SW_PLAIN} (no confidence)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--maps", nargs="+", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--del-thr", type=float, default=0.6)
    ap.add_argument("--zero-ch", default="",
                    help="ablation: zero these input planes at inference (comma separated): conf=confidence, plow=low percentile, "
                         "rad=radius, tang=two tangent planes, junc=junction plane; with --topo also end/bnd/ill/topo "
                         "(topo=all three topology planes). "
                         "Planes missing from the layout are ignored with a warning")
    ap.add_argument("--rectify", action="store_true",
                    help="[off by default, no metric gain] geometric rectification after extraction (line fit, collinear merge, "
                         "dedup) to remove the staircase from 1 cm depth bins")
    ap.add_argument("--extract", default="cc2d", choices=["dil", "cc2d"],
                    help="dil=dilate then 3D thinning (kept for comparison); cc2d=3D components, each thinned in top view (width independent, parallel pipes stay apart)")
    ap.add_argument("--dil", default="2",
                    help="dilation before dil extraction: auto=adapt to lateral mask width (target >=5 px, lateral only); integer=fixed isotropic iterations")
    ap.add_argument("--clamp-tau", type=float, default=0.0,
                    help="cl = max(cl, occ_in*[c>=tau]); <=0 disables")
    ap.add_argument("--legacy-del", action="store_true",
                    help="old multiplicative deletion cl*=(1-del)")
    ap.add_argument("--no-field", action="store_true", help="diagnostic: zero the field channels of --v2")
    ap.add_argument("--edit", action="store_true",
                    help="editor mode: input occupancy plus BEV additions minus confident BEV deletions (del>thr_px); "
                         "the input keeps coverage, the BEV output cleans and bridges")
    ap.add_argument("--iters", type=int, default=1,
                    help="inference rounds: each round merges new output segments (cc2d) back into the input; 1=single pass")
    args = ap.parse_args()
    if args.topo:
        if args.v2 or args.field:
            raise SystemExit("--topo is incompatible with --v2/--field (they use the IN_CH_V2 layout)")
        args.lean = True                 # the first 27 topo channels equal the lean layout
    if args.lean:
        args.attr = True                 # the lean layout still carries confidence/p_low
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.sw is None:
        if SW_ATTR.is_dir():
            args.sw = SW_ATTR
        else:
            print(f"[warn] {SW_ATTR} missing, falling back to {SW_PLAIN} (no edge confidence, using 1.0)", flush=True)
            args.sw = SW_PLAIN
    if args.v2 or args.field:
        in_ch = IN_CH_V2
    elif args.topo:
        in_ch = IN_CH_TOPO
    elif args.lean:
        in_ch = IN_CH_LEAN
    else:
        in_ch = IN_CH if args.attr else IN_CH_V1
    # The confidence channel depends on the layout; a wrong index would read p_low as confidence
    ch_conf = CH_CONF_LEAN if args.lean else CH_CONF
    ch_plow = CH_PLOW_LEAN if args.lean else CH_PLOW
    if args.v2:
        from .bev_unet import BevUNet
        m = BevUNet(in_ch, OUT_CH_V2)
    else:
        from monai.networks.nets import BasicUNet
        m = BasicUNet(spatial_dims=2, in_channels=in_ch,
                      out_channels=OUT_CH, features=(32, 64, 128, 256, 512, 32))
    m.load_state_dict(torch.load(args.ckpt, map_location=device))
    m = m.to(device).eval()
    print(f"[apply_bev] in={in_ch} lean={args.lean} topo={args.topo} ch_conf={ch_conf} sw={args.sw} "
          f"clamp_tau={args.clamp_tau} del_thr={args.del_thr} legacy_del={args.legacy_del}",
          flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    warned_conf = False
    from scipy.ndimage import binary_dilation
    from topocognnet.reconstructor.engine.eval_battery import skeleton_graph
    for M in args.maps:
        dst = args.out / f"{M}_swgraph.json"
        if dst.exists():
            print("skip", M, flush=True); continue
        g = json.loads((args.sw / f"{M}_skelgraph.json").read_text())
        n_miss = sum(1 for e in g.get("edges", []) if e.get("confidence") is None)
        if n_miss and not warned_conf:
            print(f"[warn] {M}: {n_miss}/{len(g.get('edges', []))} edges lack confidence, using 1.0"
                  f" (clamp and per-pixel threshold keep all input strokes; shown once)", flush=True)
            warned_conf = True
        fld = None
        if args.v2 or args.field:
            fld = survey_field(M)
            if args.no_field:
                fld = np.zeros_like(fld)
        R_fld = _load_R(M) if args.iters > 1 else None
        if args.iters > 1 and R_fld is None:
            print(f"[warn] {M}: no radius field in {SW_EXTRA}, new edges take the nearest input radius", flush=True)
        g_cur = g
        for it in range(max(1, args.iters)):
            x_full = rasterize_bev_input(g_cur, lean=args.lean, topo=args.topo)
            if args.zero_ch:
                _Z = {"conf": [ch_conf], "plow": [ch_plow], "junc": [NZ]}
                if not args.lean:                  # the lean layout has no radius/tangent planes
                    _Z.update({"rad": [NZ + 1], "tang": [NZ + 2, NZ + 3]})
                if args.topo:
                    _Z.update({"end": [CH_END_TOPO], "bnd": [CH_BND_TOPO],
                               "ill": [CH_ILL_TOPO],
                               "topo": [CH_END_TOPO, CH_BND_TOPO, CH_ILL_TOPO]})
                for _k in args.zero_ch.split(","):
                    _k = _k.strip()
                    if _k in _Z:
                        for _c in _Z[_k]:
                            x_full[_c] = 0.0
                    elif _k:
                        print(f"[warn] --zero-ch {_k}: plane not in this layout, ignored", flush=True)
            x = x_full if args.attr else x_full[:IN_CH_V1]
            if fld is not None:
                x = np.concatenate([x_full, fld], 0)   # append the fused field
            with torch.no_grad():
                out = torch.sigmoid(m(torch.from_numpy(np.ascontiguousarray(x))[None]
                                      .to(device)))[0].cpu().numpy()
            cl, dl = out[:NZ], out[NZ + 1]
            occ_in = x_full[:NZ]                                  # input occupancy per depth bin
            c = x_full[ch_conf]                                   # confidence plane, 0 off the strokes
            n_clamp = 0
            if args.clamp_tau > 0:
                keep_in = occ_in * (c >= args.clamp_tau)[None]
                n_clamp = int(((keep_in > 0.5) & (cl <= args.thr)).sum())
                cl = np.maximum(cl, keep_in)
            if args.legacy_del:
                kill = None
                cl = cl * (1.0 - dl[None])
            else:
                thr_px = args.del_thr + (1.0 - args.del_thr) * c
                kill = dl > thr_px
                cl = cl * (1.0 - kill[None].astype(np.float32))
            if it + 1 >= args.iters:
                break
            # merge new output segments back into the input
            from .bev_extract import extract_cc2d
            nd_i, ed_i = extract_cc2d(cl > args.thr)
            px_before = int((occ_in.max(0) > 0.5).sum())
            g_next, n_new, L_new = iterate_graph(g_cur, cl, nd_i, ed_i, R_fld, lean=args.lean,
                                                 topo=args.topo)
            px_after = int((rasterize_bev_input(g_next, lean=args.lean,
                                                topo=args.topo)[:NZ].max(0) > 0.5).sum())
            print(f"  [iter {it}] {M} out_edges={len(ed_i)} out_deg1={_deg1(ed_i)} "
                  f"in_edges={len(g_cur['edges'])} in_deg1={_deg1(g_cur['edges'])} -> "
                  f"new_edges={n_new} new_len={L_new:.2f}m new_px={px_after - px_before} "
                  f"mask={int((cl > args.thr).sum())}vox", flush=True)
            if n_new == 0:
                print(f"  [iter {it}] {M} no new segments, stopping early", flush=True)
                break
            g_cur = g_next
        mask = np.repeat(cl > args.thr, 2, axis=0)
        if args.edit:
            # keep input occupancy unless confidently deleted, add the BEV output
            keep = ~kill if kill is not None else ~(dl > args.del_thr)
            inp = np.repeat((occ_in > 0.5) & keep[None], 2, axis=0)
            mask = mask | inp
        if args.extract == "cc2d":
            from .bev_extract import extract_cc2d
            nodes, edges = extract_cc2d(cl > args.thr)
        else:
            nodes, edges = skeleton_graph(_dilate_for_skeleton(mask, args.dil))
        d = {"nodes": [{"id": n.id, "pos": list(n.coord), "node_kind": n.type}
                       for n in nodes],
             "edges": [{"id": i, "u": e["u"], "v": e["v"],
                        "polyline": [list(p) for p in e["polyline"]],
                        "radius_profile": [0.04]} for i, e in enumerate(edges)]}
        if args.rectify:
            from .rectify import rectify
            d = rectify(d)
        dst.write_text(json.dumps(d))
        _w = getattr(_dilate_for_skeleton, "last", ("-", "-"))
        print(f"done {M} {len(edges)} edges deg1={_deg1(edges)} | width/dil={_w} | clamp+{n_clamp}px "
              f"kill={int(kill.sum()) if kill is not None else -1}px "
              f"mask={int(mask.sum())}vox"
              + (f" | iters={args.iters} in_edges_final={len(g_cur['edges'])}" if args.iters > 1 else ""),
              flush=True)


if __name__ == "__main__":
    main()
