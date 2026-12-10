"""Corruption Injector: turns a clean GT graph into a realistic broken graph.

Each clean pipe gets a deviation field from the 1D diffusion model (Frenet displacement, radius
error, visibility); invisible stretches become breaks, fragment endpoints are re-clustered into
nodes, and calibrated false edges, ghost echoes, gaps and confidences are added.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import joblib

from .align_pred import _resample, _frenet, _occlusion_of_points, N_PTS
from .edge_diffusion import sample as diffusion_sample
from .conf_lib import load_conf_lib, densify as _densify5, label_of, depth_bin as _depth_bin, MATCH_TOL

CHUNK_M = 0.35   # m; long edges are sampled in chunks (the diffusion model saw edges <= 0.55 m)
# per-point provenance profiles, sliced with radius_profile; reduced to scalars unless keep_profiles
PROV_PROFILES = ("disp_profile", "dr_profile", "vis_p_profile", "src_profile")


def graph_box(graph_dict: dict) -> tuple[float, float, float]:
    """Observable box (zmax, ymax, xmax); GT extends 24 cm beyond it, predictions do not."""
    v = (graph_dict.get("metadata") or {}).get("volume") or {}
    gs, ps = v.get("patch_grid_shape"), v.get("patch_size")
    if gs and ps:
        return float(gs[0] * ps[0]), float(gs[1] * ps[1]), float(gs[2] * ps[2])
    return 0.24, 4.16, 4.16


def clip_edges_to_box(edges: list, box) -> list:
    """Clip edge polylines to the box, keeping inside runs; new cut ends get u/v = -1.

    Polylines are densified to 2 cm first, since simplified GT may have only two vertices.
    """
    zm, ym, xm = box
    out = []
    for e in edges:
        pl = np.asarray(e.get("polyline") or [], float)
        if len(pl) < 2:
            continue
        ins0 = ((pl[:, 0] >= 0) & (pl[:, 0] <= zm) & (pl[:, 1] >= 0) & (pl[:, 1] <= ym)
                & (pl[:, 2] >= 0) & (pl[:, 2] <= xm))
        if ins0.all():
            out.append(e)
            continue
        L = float(np.sum(np.linalg.norm(np.diff(pl, axis=0), axis=1)))
        dp = _resample(pl, max(2, int(L / 0.02) + 1))
        ins = ((dp[:, 0] >= 0) & (dp[:, 0] <= zm) & (dp[:, 1] >= 0) & (dp[:, 1] <= ym)
               & (dp[:, 2] >= 0) & (dp[:, 2] <= xm))
        r = float(np.mean(e.get("radius_profile") or [0.02]))
        k = 0
        n = len(dp)
        while k < n:
            if not ins[k]:
                k += 1; continue
            j = k
            while j < n and ins[j]:
                j += 1
            if (j - k) >= 2 and (j - k) * 0.02 >= 0.04:
                seg = {**e, "polyline": [list(map(float, q)) for q in dp[k:j]],
                       "u": e["u"] if (k == 0 and ins0[0]) else -1,
                       "v": e["v"] if (j == n and ins0[-1]) else -1,
                       "radius_profile": [r] * (j - k),
                       "depth_profile": [float(q[0]) for q in dp[k:j]]}
                out.append(seg)
            k = j
    return out


class EdgeCorruptor:
    """Corruption Injector; all noise is learned or calibrated from Patch Reconstructor outputs."""

    def __init__(self, ckpt: str | Path, *, seed: int = 0, params_dir: str | Path | None = None,
                 node_miss: bool = False, ghost: bool = True, conf_lib: str | Path | None = None,
                 ghost_lib: str | Path | None = None):
        self.ckpt = str(ckpt)
        d = Path(params_dir) if params_dir else Path(ckpt).parent
        p = np.load(d / "corruption_params.npz", allow_pickle=True)
        # confidence library; without it edges keep class-code confidences
        self.conf_lib = load_conf_lib(conf_lib)
        # false-edge depth reweighting
        self.false_depth_weight = (np.asarray(self.conf_lib.false_depth_weight, float)
                                   if self.conf_lib is not None else None)
        self.tau = float(p["tau"]); self.min_frag = float(p["min_frag"])
        self.spurious_lib = p["spurious_lib"]
        self.count_model = joblib.load(d / "spurious_count.joblib")
        # long false fragments (3-30 cm) with their own count model
        self.spurious_long_lib = p["spurious_long_lib"] if "spurious_long_lib" in p else None
        try:
            self.count_long_model = joblib.load(d / "spurious_long_count.joblib")
        except Exception:
            self.count_long_model = None
        # node-detection failure is off by default; it drops whole branches
        self.node_miss = node_miss
        try:
            self.miss_model = joblib.load(d / "node_miss.joblib")["model"]
        except Exception:
            self.miss_model = None
        self.ghost = ghost
        # knobs fitted by sw_calibrate.py
        self.bridge_len = float(p["bridge_len"]) if "bridge_len" in p else 0.0
        self.bridge_p = float(p["bridge_p"]) if "bridge_p" in p else 0.0
        # breaks < 10 cm are bridged with bridge_p, longer ones with bridge_p_long
        self.bridge_p_long = float(p["bridge_p_long"]) if "bridge_p_long" in p else self.bridge_p
        self.ghost_p = float(p["ghost_p_bundle"]) if "ghost_p_bundle" in p else 0.35
        self.gap_lib = p["gap_lib"] if "gap_lib" in p else None      # rows [length, depth, interior]
        self.gap_rate = float(p["gap_rate"]) if "gap_rate" in p else 0.0
        self.drop_lib = p["drop_lib"] if "drop_lib" in p else None   # depths of fully missing pipes
        self.edge_drop_rate = float(p["edge_drop_rate"]) if "edge_drop_rate" in p else 0.0
        # chance of visible islands inside long interior gaps (training only, off by default)
        self.gap_island_p = float(p["gap_island_p"]) if "gap_island_p" in p else 0.0
        self.smallgap_lib = p["smallgap_lib"] if "smallgap_lib" in p else None  # 2-10 cm break lengths
        self.ghost_lib = p["ghost_lib"] if "ghost_lib" in p else None  # bundle rows for the fallback ghost injector
        # ghost geometry library (ghost_calibrate.py); None falls back to ghost bundles
        from .ghost import load_ghost_lib
        self.ghost_echo_lib = load_ghost_lib(ghost_lib)
        self.ghost_p_ref = self.ghost_p          # ghost_p / ghost_p_ref scales the ghost rate
        self.cnt_scale_short = float(p["cnt_scale_short"]) if "cnt_scale_short" in p else 1.0
        self.cnt_scale_long = float(p["cnt_scale_long"]) if "cnt_scale_long" in p else 1.0
        self.p_passover = float(p["p_passover"]) if "p_passover" in p else 0.0
        # Poisson rate of stubs attached mid-pipe (main source of false junctions);
        # None uses the library's attached column instead
        self.attach_rate = float(p["attach_rate"]) if "attach_rate" in p else None
        # global deformation scale fitted to sliding-window fusion outputs
        self.disp_scale = float(p["disp_scale"]) if "disp_scale" in p else 1.0
        self.rng = np.random.default_rng(seed); self.seed = seed

    def _depth_w(self, z) -> np.ndarray:
        """False-edge depth-bin weights for z (all ones without a library)."""
        z = np.atleast_1d(np.asarray(z, float))
        if self.false_depth_weight is None:
            return np.ones(len(z))
        b = np.clip(np.searchsorted([0.06, 0.12, 0.18], z, side="right"), 0, len(self.false_depth_weight) - 1)
        return self.false_depth_weight[b]

    def corrupt(self, graph_dict: dict, *, severity: float = 1.0,
                keep_profiles: bool = False) -> tuple[dict, dict]:
        # s in [0, 1] interpolates the calibrated noise; s > 1 extrapolates counts linearly,
        # caps deformation at 1 and anneals bridging
        s = max(0.0, float(severity))
        sg = min(s, 1.0)
        n_clean_nodes = len(graph_dict.get("nodes", []))
        if self.node_miss and self.miss_model is not None:
            graph_dict = self._apply_node_miss(graph_dict, severity=s)
        box = graph_box(graph_dict)
        # full GT including the halo, so gt_frac follows the convention of predicted graphs
        gt_full = [np.asarray(e["polyline"], float) for e in graph_dict.get("edges", [])
                   if len(e.get("polyline") or []) >= 2]
        edges = clip_edges_to_box(graph_dict.get("edges", []), box)
        edges = [e for e in edges if len(e.get("polyline") or []) >= 2]
        if not edges:
            return {**graph_dict, "nodes": [], "edges": []}, {"dropped": 0, "spurious": 0}
        gt_polys = [np.asarray(e["polyline"], float) for e in edges]
        self._box = box

        # 1. Conditioning over the whole map: long edges are split into patch-sized chunks that
        #    share joint points, so breaks come only from the learned visibility.
        conds, kcounts, gp_par, radii = [], [], [], []
        for i, e in enumerate(edges):
            pl = np.asarray(e["polyline"], float)
            L = float(np.sum(np.linalg.norm(np.diff(pl, axis=0), axis=1)))
            k = max(1, int(round(L / CHUNK_M)))
            dense = _resample(pl, (N_PTS - 1) * k + 1)
            r = float(np.mean(e.get("radius_profile") or [0.02]))
            gp_par.append(dense); radii.append(r); kcounts.append(k)
            for c in range(k):
                gp = dense[c * (N_PTS - 1): c * (N_PTS - 1) + N_PTS]
                occ = _occlusion_of_points(gp, gt_polys, i)
                mid = gp[len(gp) // 2]; dens = sum(
                    1 for q in gt_polys if q.size and np.any((np.abs(q[:, 1] - mid[1]) < 0.12) & (np.abs(q[:, 2] - mid[2]) < 0.12)))
                curv = np.linalg.norm(np.gradient(np.gradient(gp, axis=0), axis=0), axis=1)
                conds.append(np.stack([gp[:, 0], np.full(N_PTS, r), np.full(N_PTS, occ),
                                       np.full(N_PTS, float(dens)), curv], axis=1))
        cond = np.asarray(conds, np.float32)

        # 2. Sample the deviation field and stitch chunks; each chunk gets a linearly decaying
        #    offset that makes it continuous with the previous one.
        disp_c, dr_c, vis_c, visp_c = diffusion_sample(
            self.ckpt, cond, seed=int(self.rng.integers(1 << 30)), with_vis_p=True)
        world_disps, dr_par, vis_par, visp_par = [], [], [], []
        ci = 0
        for i, k in enumerate(kcounts):
            wd = drs = vs = vps = None
            for c in range(k):
                gp = gp_par[i][c * (N_PTS - 1): c * (N_PTS - 1) + N_PTS]
                w = np.einsum("nij,ni->nj", _frenet(gp), disp_c[ci + c])
                d, v, vp = dr_c[ci + c], vis_c[ci + c], visp_c[ci + c]
                if wd is None:
                    wd, drs, vs, vps = w, d, v, vp
                else:
                    ramp = np.linspace(1.0, 0.0, N_PTS)[:, None]
                    w = w + (wd[-1] - w[0])[None, :] * ramp
                    wd = np.concatenate([wd[:-1], w]); drs = np.concatenate([drs[:-1], d])
                    vs = np.concatenate([vs[:-1], v]); vps = np.concatenate([vps[:-1], vp])
            if k > 1 and len(wd) >= 7:
                # smooth the kinks left at chunk joints
                pad = np.pad(wd, ((2, 2), (0, 0)), mode="edge")
                ker = np.ones(5, dtype=np.float64) / 5.0
                wd = np.stack([np.convolve(pad[:, c], ker, mode="valid")
                               for c in range(wd.shape[1])], axis=1)
            world_disps.append(wd * sg * self.disp_scale); dr_par.append(drs); vis_par.append(vs)
            visp_par.append(np.asarray(vps, float))
            ci += k

        # 2b. Shared node jitter: a junction is one physical point, so all incident pipe ends
        # move by the mean displacement.
        node_pos = {n["id"]: np.asarray(n["pos"], float) for n in graph_dict.get("nodes", [])}
        from collections import defaultdict
        node_ends = defaultdict(list)
        for i, e in enumerate(edges):
            node_ends[e["u"]].append((i, 0)); node_ends[e["v"]].append((i, len(gp_par[i]) - 1))
        node_disp = {nid: np.mean([world_disps[i][a] for i, a in lst], axis=0)
                     for nid, lst in node_ends.items()}

        # 2c. Missing parts: whole-pipe dropouts, interior gaps (with >= 10 cm visible stubs on
        #     both sides) and end gaps. Locked runs are never bridged; gap_marks keeps each
        #     injected interval for Graph Refiner supervision.
        locked = [np.zeros(len(g), bool) for g in gp_par]
        gap_marks = [[] for _ in gp_par]
        if self.drop_lib is not None and len(self.drop_lib) and self.edge_drop_rate > 0 \
                and len(gp_par):
            ez = np.array([g[:, 0].mean() for g in gp_par])
            for _ in range(int(self.rng.poisson(self.edge_drop_rate * s))):
                gz = float(self.drop_lib[self.rng.integers(len(self.drop_lib))])
                w = 1.0 / (0.02 + np.abs(ez - gz))
                i = int(self.rng.choice(len(gp_par), p=w / w.sum()))
                vis_par[i][:] = 0.0
                locked[i][:] = True
                gap_marks[i].append((0, len(gp_par[i]), "dropout"))
        if self.gap_lib is not None and len(self.gap_lib) and self.gap_rate > 0:
            n_gap = int(self.rng.poisson(self.gap_rate * s))
            cand = [(i, j) for i in range(len(gp_par))
                    for j in range(0, len(gp_par[i]), 4) if not locked[i][j]]
            if n_gap and cand:
                zs = np.array([gp_par[i][j, 0] for i, j in cand])
                for _ in range(n_gap):
                    row = self.gap_lib[self.rng.integers(len(self.gap_lib))]
                    glen, gz = float(row[0]), float(row[1])
                    interior = bool(row[2] >= 0.5) if len(row) > 2 else True
                    w = 1.0 / (0.02 + np.abs(zs - gz))
                    i, j = cand[int(self.rng.choice(len(cand), p=w / w.sum()))]
                    gp = gp_par[i]
                    n_i = len(gp)
                    spacing = float(np.sum(np.linalg.norm(np.diff(gp, axis=0), axis=1))) / max(n_i - 1, 1)
                    run = max(1, int(glen / max(spacing, 1e-6)))
                    margin = max(2, int(0.10 / max(spacing, 1e-6)))
                    if interior:
                        if n_i < run + 2 * margin:      # too short: shrink the gap, keep the stubs
                            run = n_i - 2 * margin
                            if run < 1:
                                continue
                        a = max(margin, min(j - run // 2, n_i - margin - run))
                        b = a + run
                    else:
                        a, b = (0, min(n_i, run)) if self.rng.random() < 0.5 \
                            else (max(0, n_i - run), n_i)
                    vis_par[i][a:b] = 0.0
                    locked[i][a:b] = True
                    gap_marks[i].append((a, b, "gap" if interior else "gap_end"))
                    # optionally keep 1-2 visible islands (6-20 cm) inside a long interior gap
                    if interior and self.gap_island_p > 0 \
                            and (b - a) * spacing > 0.35 \
                            and self.rng.random() < self.gap_island_p:
                        for _ in range(int(self.rng.integers(1, 3))):
                            il = max(2, int(self.rng.uniform(0.06, 0.20) / max(spacing, 1e-6)))
                            lo, hi = a + margin, b - margin - il
                            if hi <= lo:
                                continue
                            ia = int(self.rng.integers(lo, hi)); ib = ia + il
                            vis_par[i][ia:ib] = 1.0
                            locked[i][ia:ib] = False
                            gap_marks[i].append((ia, ib, "island"))

        # 3. apply per edge -> fragments (dicts with polyline and radius profile)
        fragments = []
        erased, break_ends, islands = [], [], []      # supervision for the Graph Refiner
        for i, e in enumerate(edges):
            gp = gp_par[i]
            npts = len(gp)
            noisy_pts = gp + world_disps[i]
            if e["u"] in node_pos:                     # snap shared junction endpoint
                noisy_pts[0] = node_pos[e["u"]] + node_disp[e["u"]]
            if e["v"] in node_pos:
                noisy_pts[-1] = node_pos[e["v"]] + node_disp[e["v"]]
            # keep the deformed pipe inside the observable box
            zm, ym, xm = self._box
            noisy_pts = np.clip(noisy_pts, [0.0, 0.0, 0.0], [zm, ym, xm])
            rprof = np.clip(radii[i] + dr_par[i] * sg, 1e-3, None)
            v = np.asarray(vis_par[i], float)
            if sg <= 0.999:
                # below full severity, restore whole invisible runs so gaps stay contiguous;
                # locked runs are already scaled through Poisson(rate * s)
                v = v.copy()
                k2 = 0
                while k2 < npts:
                    if v[k2] >= 0.5:
                        k2 += 1; continue
                    j2 = k2
                    while j2 < npts and v[j2] < 0.5:
                        j2 += 1
                    if not locked[i][k2:j2].any() and self.rng.random() > sg:
                        v[k2:j2] = 1.0
                    k2 = j2
            if self.bridge_p > 0 and npts > 1:
                # The visibility head learned patch-seam breaks that sliding-window fusion does
                # not have, so short invisible runs are restored with probability bridge_p.
                anneal = 1.0 if s <= 1.0 else max(0.0, 2.0 - s)
                spacing = float(np.sum(np.linalg.norm(np.diff(gp, axis=0), axis=1))) / (npts - 1)
                v = self._bridge_runs(v, spacing, self.bridge_p * anneal, locked[i],
                                      self.bridge_p_long * anneal)
                if self.smallgap_lib is not None and len(self.smallgap_lib):
                    v = self._resize_small_runs(v, spacing, locked[i])
            # record erased runs (cut/gap/gap_end/dropout), break ends and visible islands
            k2 = 0
            while k2 < npts:
                if v[k2] >= 0.5:
                    k2 += 1; continue
                j2 = k2
                while j2 < npts and v[j2] < 0.5:
                    j2 += 1
                kind = "cut"
                for (ma, mb, kd) in gap_marks[i]:
                    if kd != "island" and ma < j2 and k2 < mb:
                        kind = kd; break
                if j2 - k2 >= 2:
                    erased.append({"edge": int(e.get("id", i)), "kind": kind,
                                   "pts": [list(map(float, q)) for q in gp[k2:j2:2]]})
                if k2 > 0:
                    break_ends.append([float(x) for x in noisy_pts[k2 - 1]])
                if j2 < npts:
                    break_ends.append([float(x) for x in noisy_pts[j2]])
                k2 = j2
            for (ma, mb, kd) in gap_marks[i]:
                if kd == "island":
                    islands.append({"edge": int(e.get("id", i)),
                                    "pts": [list(map(float, q)) for q in gp[ma:mb:2]]})
            # cut into visible runs; fragments carry provenance (source edge, displacement, dr, vis_p)
            disp_n = np.linalg.norm(noisy_pts - gp, axis=1)
            src_id = int(e.get("id", i))
            k = 0
            while k < npts:
                if v[k] < 0.5:
                    k += 1; continue
                j = k
                while j < npts and v[j] >= 0.5:
                    j += 1
                seg = noisy_pts[k:j]
                if len(seg) >= 2 and np.linalg.norm(seg[-1] - seg[0]) >= self.min_frag:
                    fragments.append({"poly": seg, "rad": rprof[k:j].tolist(),
                                      "material": e.get("material", "UNK"),
                                      "src_edge": src_id,
                                      "disp": disp_n[k:j].tolist(),
                                      "dr": (dr_par[i][k:j] * sg).tolist(),
                                      "vis_p": visp_par[i][k:j].tolist()})
                k = j

        # 4. re-infer structure from fragment endpoints
        nodes, out_edges = self._reinfer(fragments)
        # 4b. pass-over false junctions where two pipes cross in plan at a small depth difference
        if self.p_passover > 0:
            self._add_passover_junctions(nodes, out_edges, gt_polys, severity=s)

        # 5. short false edges: learned count, empirical geometry
        occ_mean = float(np.mean(cond[:, :, 2])) if cond.size else 0.0
        depth_mean = float(np.mean(cond[:, :, 0])) if cond.size else 0.1
        patch_feat = [occ_mean, float(len(edges)), depth_mean]
        self._add_spurious(nodes, out_edges, gt_polys, severity=s, patch_feat=patch_feat)
        # long false fragments (3-30 cm); attached ones create false junctions
        self._add_spurious_long(nodes, out_edges, gt_polys, severity=s, patch_feat=patch_feat)

        # 5b. ghost echoes (see ghost.py)
        if self.ghost and self.ghost_echo_lib is not None:
            from .ghost import add_ghost_echoes
            add_ghost_echoes(nodes, out_edges, gt_polys, self.rng, self.ghost_echo_lib,
                             severity=s, rate_scale=self.ghost_p / max(self.ghost_p_ref, 1e-9),
                             box=box, depth_weight=self.false_depth_weight, conf_lib=self.conf_lib)
        elif self.ghost:
            from .ghost import add_ghost_bundles
            add_ghost_bundles(nodes, out_edges, gt_polys, self.rng, severity=s,
                              p_bundle=self.ghost_p, bundle_lib=self.ghost_lib,
                              zmax=box[0], conf_lib=self.conf_lib,
                              depth_weight=self.false_depth_weight)

        # 6. confidence and p_low for every edge, drawn from the library as on predicted graphs
        self._emit_confidence(nodes, out_edges, gt_full, keep_profiles=keep_profiles)

        noisy = {"graph_id": f"{graph_dict.get('graph_id','g')}_noisy",
                 "nodes": nodes, "edges": out_edges,
                 "metadata": {**(graph_dict.get("metadata") or {}), "corruption": "edge_diffusion"}}
        info = {"dropped": max(0, n_clean_nodes - sum(1 for n in nodes if not n.get("spurious"))),
                "n_fragments": len(fragments), "spurious": sum(1 for e in out_edges if e.get("spurious")),
                "severity": s, "erased": erased, "break_ends": break_ends, "islands": islands}
        return noisy, info

    def _emit_confidence(self, nodes, edges, gt_full, *, keep_profiles=False):
        """Write length, gt_frac, label, confidence and p_low on every output edge.

        Labels come from gt_frac for all edges, as on predicted graphs; true edges draw confidence
        conditioned on d_mean, so larger offsets get lower confidence.
        """
        from scipy.spatial import cKDTree
        lib = self.conf_lib
        gt_pts = [_densify5(p) for p in gt_full if len(p) >= 2]
        gt_pts = np.concatenate(gt_pts) if gt_pts else np.zeros((0, 3))
        tree = cKDTree(gt_pts) if len(gt_pts) else None
        for e in edges:
            pl = np.asarray(e["polyline"], float)
            if len(pl) < 2:
                continue
            L = float(np.sum(np.linalg.norm(np.diff(pl, axis=0), axis=1)))
            e["length"] = L
            d = _densify5(pl)
            z = float(d[:, 0].mean()) if len(d) else float(pl[:, 0].mean())
            if tree is not None and len(d):
                dist = tree.query(d)[0]
                gt_frac = float(np.mean(dist <= MATCH_TOL)); d_mean = float(dist.mean())
            else:
                gt_frac, d_mean = 0.0, 9.0
            e["gt_frac"] = gt_frac; e["label"] = label_of(gt_frac)
            # reduce provenance profiles to scalars
            if "disp_profile" in e:
                dp = np.asarray(e["disp_profile"], float)
                e["disp_rms"] = float(np.sqrt(np.mean(dp ** 2))) if len(dp) else 0.0
                e["disp_max"] = float(dp.max()) if len(dp) else 0.0
            if "vis_p_profile" in e and len(e["vis_p_profile"]):
                e["vis_p_mean"] = float(np.mean(e["vis_p_profile"]))
            if "src_profile" in e:
                e["src_edges"] = sorted({int(s) for s in e["src_profile"]})
            if not keep_profiles:
                for k in PROV_PROFILES:
                    e.pop(k, None)
            if lib is None:
                continue
            d_cond = d_mean if e["label"] == "true" else None
            c, p_low = lib.sample(e["label"], z, L, self.rng, d_cond=d_cond)
            e["confidence"] = c; e["p_low"] = p_low
        if lib is None:
            return
        # node confidence = mean of incident edge confidences
        from collections import defaultdict
        inc = defaultdict(list)
        for e in edges:
            if "confidence" in e:
                inc[e["u"]].append(e["confidence"]); inc[e["v"]].append(e["confidence"])
        for nd in nodes:
            if nd["id"] in inc:
                nd["confidence"] = float(np.mean(inc[nd["id"]]))

    def _bridge_runs(self, v: np.ndarray, spacing: float, bp: float,
                     locked: np.ndarray | None = None,
                     bp_long: float | None = None) -> np.ndarray:
        """Bridge invisible runs: < 10 cm with bp, longer with bp_long; locked runs never."""
        vb = v >= 0.5
        n = len(vb); k = 0
        while k < n:
            if vb[k]:
                k += 1; continue
            j = k
            while j < n and not vb[j]:
                j += 1
            p_use = bp if (j - k) * spacing < 0.10 else (bp_long if bp_long is not None else 0.0)
            if (locked is None or not locked[k:j].any()) and self.rng.random() < p_use:
                vb[k:j] = True
            k = j
        return vb.astype(float)

    def _resize_small_runs(self, v: np.ndarray, spacing: float, locked: np.ndarray) -> np.ndarray:
        """Resample the length of surviving short breaks (< 10 cm) from the observed small-gap library."""
        vb = v >= 0.5
        n = len(vb); k = 0
        while k < n:
            if vb[k]:
                k += 1; continue
            j = k
            while j < n and not vb[j]:
                j += 1
            if (j - k) * spacing < 0.10 and not locked[k:j].any():
                tgt = float(self.smallgap_lib[self.rng.integers(len(self.smallgap_lib))])
                w = max(1, int(round(tgt / max(spacing, 1e-6))))
                c = (k + j) // 2
                a = max(0, c - w // 2); b = min(n, a + w)
                if not locked[a:b].any():
                    vb[k:j] = True
                    vb[a:b] = False
                    j = max(j, b)
            k = j
        return vb.astype(float)

    # learned node-detection failure: a missed junction passes through, a missed endpoint retracts
    def _apply_node_miss(self, g, *, severity):
        from .calibrate import node_features
        nodes = g.get("nodes", []); edges = g.get("edges", [])
        if not nodes or not edges:
            return g
        gt_polys = [np.asarray(e["polyline"], float) for e in edges if e.get("polyline")]
        NX = node_features(g, gt_polys)
        if NX.shape[0] == 0:
            return g
        pmiss = self.miss_model.predict_proba(NX)[:, 1] * severity
        missed = np.where(self.rng.random(len(nodes)) < pmiss)[0]
        if len(missed) == 0:
            return g
        id_of = [n["id"] for n in nodes]
        from collections import defaultdict
        inc = defaultdict(list)
        for ei, e in enumerate(edges):
            inc[e["u"]].append(ei); inc[e["v"]].append(ei)
        drop, add = set(), []
        for i in missed:
            nid = id_of[i]
            incid = [ei for ei in inc[nid] if ei not in drop]
            if not incid:
                continue
            if len(incid) >= 2:                        # pass-through: merge 2 straightest, drop other branches
                dirs = [self._edge_dir_at(edges[ei], nid) for ei in incid]
                best, bd = None, 2.0
                for a in range(len(incid)):
                    for b in range(a + 1, len(incid)):
                        dp = float(np.dot(dirs[a], dirs[b]))
                        if dp < bd:
                            bd, best = dp, (a, b)
                ea, eb = incid[best[0]], incid[best[1]]
                m = self._merge_through(edges[ea], edges[eb], nid)
                if m is not None:
                    add.append(m)
                drop.update(incid)
            else:                                      # missed endpoint: drop the stub
                drop.add(incid[0])
        kept = [e for ei, e in enumerate(edges) if ei not in drop] + add
        used = {e["u"] for e in kept} | {e["v"] for e in kept}
        g = dict(g); g["edges"] = kept
        g["nodes"] = [n for n in nodes if n["id"] in used]
        return g

    @staticmethod
    def _edge_dir_at(e, nid):
        pl = np.asarray(e["polyline"], float)
        if len(pl) < 2:
            return np.array([0.0, 1.0, 0.0])
        d = (pl[1] - pl[0]) if e["u"] == nid else (pl[-2] - pl[-1])
        n = np.linalg.norm(d)
        return d / n if n > 1e-9 else d

    @staticmethod
    def _merge_through(ea, eb, nid):
        pa = np.asarray(ea["polyline"], float); ra = list(ea.get("radius_profile") or [])
        pb = np.asarray(eb["polyline"], float); rb = list(eb.get("radius_profile") or [])
        far_a = ea["v"] if ea["u"] == nid else ea["u"]
        far_b = eb["v"] if eb["u"] == nid else eb["u"]
        if far_a == far_b:
            return None
        if ea["u"] == nid:                    # orient pa to END at nid
            pa = pa[::-1]; ra = ra[::-1]
        if eb["v"] == nid:                    # orient pb to START at nid
            pb = pb[::-1]; rb = rb[::-1]
        poly = np.concatenate([pa, pb[1:]], axis=0)
        if len(ra) != len(pa):
            ra = [float(np.mean(ra)) if ra else 0.02] * len(pa)
        if len(rb) != len(pb):
            rb = [float(np.mean(rb)) if rb else 0.02] * len(pb)
        rad = ra + rb[1:]
        return {"id": ea["id"], "u": far_a, "v": far_b, "exists": True,
                "polyline": poly.tolist(), "radius_profile": rad,
                "depth_profile": [float(p[0]) for p in poly],
                "material": ea.get("material", "UNK"), "length": 0.0, "curvature_max": 0.0,
                "parallel_group": -1, "confidence": 1.0, "observed": True, "frontier": False}

    # structure re-inference: cluster endpoints, build edges, fold degree-2 nodes
    def _reinfer(self, fragments):
        ends = []
        for fi, fr in enumerate(fragments):
            ends.append((fr["poly"][0], fi, 0)); ends.append((fr["poly"][-1], fi, 1))
        pts = np.array([e[0] for e in ends]) if ends else np.zeros((0, 3))
        # single-linkage clustering: all endpoints within tau join one node
        n = len(ends); parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x

        if n:
            from scipy.spatial import cKDTree
            for a, b in cKDTree(pts).query_pairs(self.tau):
                parent[find(a)] = find(b)
        roots, cluster_of, groups = {}, np.zeros(n, int), []
        for i in range(n):
            r = find(i)
            if r not in roots:
                roots[r] = len(groups); groups.append([])
            cluster_of[i] = roots[r]; groups[cluster_of[i]].append(pts[i])
        centers = [np.mean(gp, axis=0) for gp in groups]
        frag_ends = {}
        for k, (_, fi, side) in enumerate(ends):
            frag_ends[(fi, side)] = cluster_of[k]
        # build edges (fragment = edge between its two end-clusters)
        raw_edges = []
        for fi, fr in enumerate(fragments):
            u, v = frag_ends[(fi, 0)], frag_ends[(fi, 1)]
            if u == v:
                continue
            n = len(fr["poly"])
            raw_edges.append({"u": u, "v": v, "poly": fr["poly"], "rad": fr["rad"], "material": fr["material"],
                              # provenance profiles, same length as rad
                              "disp": list(fr.get("disp") or [0.0] * n),
                              "dr": list(fr.get("dr") or [0.0] * n),
                              "visp": list(fr.get("vis_p") or [1.0] * n),
                              "src": [int(fr.get("src_edge", -1))] * n})
        # fold degree-2 nodes into polylines
        nodes, edges = self._assemble(centers, raw_edges)
        return nodes, edges

    def _assemble(self, centers, raw_edges):
        from collections import defaultdict
        inc = defaultdict(list)
        for ei, e in enumerate(raw_edges):
            inc[e["u"]].append(ei); inc[e["v"]].append(ei)
        # fold chains through degree-2 clusters
        used = set(); merged = []
        deg = {c: len(inc[c]) for c in inc}

        PK = ("disp", "dr", "visp", "src")          # provenance profile keys

        def _prof(e, rev=False):
            n = len(e["poly"])
            out = {}
            for k in PK:
                v = list(e.get(k) or ([0.0] * n if k != "src" else [-1] * n))
                out[k] = v[::-1] if rev else v
            return out

        def walk(start_e, start_node):
            poly = list(raw_edges[start_e]["poly"]); rad = list(raw_edges[start_e]["rad"])
            mat = raw_edges[start_e]["material"]; used.add(start_e)
            cur = raw_edges[start_e]["v"] if raw_edges[start_e]["u"] == start_node else raw_edges[start_e]["u"]
            rev = raw_edges[start_e]["u"] != start_node
            if rev:
                poly = poly[::-1]; rad = rad[::-1]
            prof = _prof(raw_edges[start_e], rev)
            while deg.get(cur, 0) == 2:
                nxt = [x for x in inc[cur] if x not in used]
                if not nxt:
                    break
                e2 = nxt[0]; used.add(e2)
                p2 = list(raw_edges[e2]["poly"]); r2 = list(raw_edges[e2]["rad"])
                rev2 = raw_edges[e2]["u"] != cur
                if rev2:
                    p2 = p2[::-1]; r2 = r2[::-1]
                pr2 = _prof(raw_edges[e2], rev2)
                poly += p2[1:]; rad += r2[1:]
                for k in PK:
                    prof[k] += pr2[k][1:]
                cur = raw_edges[e2]["v"] if raw_edges[e2]["u"] == cur else raw_edges[e2]["u"]
            return poly, rad, mat, cur, prof

        node_used = set()
        for c in list(inc.keys()):
            if deg.get(c, 0) == 2:
                continue
            for ei in inc[c]:
                if ei in used:
                    continue
                poly, rad, mat, endc, prof = walk(ei, c)
                merged.append((c, endc, poly, rad, mat, prof)); node_used.update([c, endc])
        # leftover pure degree-2 loops are kept as they are
        for ei, e in enumerate(raw_edges):
            if ei not in used:
                merged.append((e["u"], e["v"], list(e["poly"]), list(e["rad"]), e["material"], _prof(e)))
                node_used.update([e["u"], e["v"]])
        # renumber used clusters as nodes
        remap = {c: i for i, c in enumerate(sorted(node_used))}
        deg2 = defaultdict(int)
        for u, v, *_ in merged:
            deg2[remap[u]] += 1; deg2[remap[v]] += 1
        nodes = []
        for c in sorted(node_used):
            i = remap[c]; d = deg2[i]
            kind = "ENDPOINT" if d <= 1 else ("JUNCTION" if d >= 3 else "ENDPOINT")
            pos = centers[c].tolist()
            nodes.append({"id": i, "pos": pos, "node_kind": kind, "degree": d,
                          "radius_at_node": 0.02, "depth": pos[0], "incident_dirs": [],
                          "angle_descriptor": [0.0] * 12, "material_at_node": "UNK",
                          "confidence": 0.6, "observed": True, "frontier": False})
        edges = []
        for k, (u, v, poly, rad, mat, prof) in enumerate(merged):
            uu, vv = remap[u], remap[v]
            if uu == vv:
                continue
            pl = [p.tolist() if hasattr(p, "tolist") else list(p) for p in poly]
            pl[0] = list(centers[u]); pl[-1] = list(centers[v])   # snap ends exactly onto the nodes
            plarr = np.asarray(pl, float)
            length = float(np.sum(np.linalg.norm(np.diff(plarr, axis=0), axis=1))) if len(plarr) > 1 else 0.0
            # 0.6 is a placeholder that _emit_confidence overwrites when a library is loaded
            edges.append({"id": k, "u": uu, "v": vv, "exists": True,
                          "polyline": pl,
                          "radius_profile": list(rad), "depth_profile": [float(p[0]) for p in pl],
                          "material": mat, "length": length, "curvature_max": 0.0,
                          "parallel_group": -1, "confidence": 0.6, "observed": True, "frontier": False,
                          "disp_profile": [float(x) for x in prof["disp"]],
                          "dr_profile": [float(x) for x in prof["dr"]],
                          "vis_p_profile": [float(x) for x in prof["visp"]],
                          "src_profile": [int(x) for x in prof["src"]]})
        # nodes inherit radius/material from incident edges (edge material/radius are preserved)
        from collections import defaultdict as _dd
        inc_r, inc_m = _dd(list), _dd(list)
        for e in edges:
            rm = float(np.mean(e["radius_profile"])) if e["radius_profile"] else 0.02
            inc_r[e["u"]].append(rm); inc_r[e["v"]].append(rm)
            inc_m[e["u"]].append(e["material"]); inc_m[e["v"]].append(e["material"])
        for nd in nodes:
            if nd["id"] in inc_r:
                nd["radius_at_node"] = float(np.mean(inc_r[nd["id"]]))
                mats = inc_m[nd["id"]]; nd["material_at_node"] = max(set(mats), key=mats.count)
        return nodes, edges

    @staticmethod
    def _dense_polys(gt_polys, step: float = 0.05):
        out = []
        for p in gt_polys:
            p = np.asarray(p, float)
            if len(p) < 2:
                continue
            seg = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
            out.append(_resample(p, max(2, int(seg / step) + 1)))
        return out

    def _pick_perp(self, p, t, offset, d0t, d1t, dens, dz=None):
        """Pick the perpendicular direction whose landing point best matches the target (d0, d1)."""
        best, bperp = None, None
        for _ in range(10):
            rnd = self.rng.normal(size=3)
            perp = rnd - t * np.dot(rnd, t)
            n = np.linalg.norm(perp)
            if n < 1e-9:
                continue
            perp = perp / n
            m = p + offset * perp
            if dz is not None:
                zm = getattr(self, "_box", (0.24, 4.16, 4.16))[0]
                m = m.copy(); m[0] = float(np.clip(p[0] + dz, 0.01, zm - 0.005))
            ds = sorted(float(np.min(np.linalg.norm(d - m, axis=1))) for d in dens)
            d0 = ds[0] if ds else 9.0
            d1 = ds[1] if len(ds) > 1 else 9.0
            sc = abs(d0 - d0t) + (abs(d1 - d1t) if (d1t is not None and d1t < 5.0) else 0.0)
            if best is None or sc < best:
                best, bperp = sc, perp
        return bperp

    def _add_passover_junctions(self, nodes, edges, gt_polys, *, severity):
        """Weld two real fragments into one degree-4 JUNCTION where their GT pipes cross in plan.

        Graph extraction fails to separate crossings with a small depth difference; each GT
        crossing is welded with probability p_passover * severity.
        """
        import itertools
        dens = [_resample(np.asarray(p, float), max(3, int(np.linalg.norm(
            np.asarray(p, float)[-1] - np.asarray(p, float)[0]) / 0.05) + 1))
            for p in gt_polys if len(p) >= 2]
        cands = []
        for a, b in itertools.combinations(dens, 2):
            D = np.linalg.norm(a[:, None, 1:] - b[None, :, 1:], axis=-1)   # xy distance
            ii, jj = np.unravel_index(np.argmin(D), D.shape)
            if D[ii, jj] > 0.03:
                continue
            dz = abs(float(a[ii, 0] - b[jj, 0]))
            if 0.005 < dz < 0.09:        # measured welded crossings have dz p75 of about 8.7 cm
                cands.append((a[ii], b[jj]))
        if not cands:
            return 0
        nid = max((n["id"] for n in nodes), default=-1) + 1
        eid = max((e["id"] for e in edges), default=-1) + 1
        n_added = 0
        for pa, pb in cands:
            if self.rng.random() > min(1.0, self.p_passover * severity):
                continue
            center = (np.asarray(pa) + np.asarray(pb)) / 2.0
            # the real fragments closest to pa and pb
            hosts = []
            for pt in (pa, pb):
                best, bi, bt = 1e9, None, 0
                for e in edges:
                    if e.get("spurious") or e.get("ghost"):
                        continue
                    pl = np.asarray(e["polyline"], float)
                    if len(pl) < 4:
                        continue
                    d = np.linalg.norm(pl - np.asarray(pt), axis=1)
                    t = int(d.argmin())
                    if d[t] < best:
                        best, bi, bt = float(d[t]), e, t
                if best < 0.05 and bi is not None:
                    hosts.append((bi, min(max(bt, 1), len(bi["polyline"]) - 2)))
            if len(hosts) != 2 or hosts[0][0] is hosts[1][0]:
                continue
            jid = nid; nid += 1
            nodes.append({"id": jid, "pos": [float(x) for x in center], "node_kind": "JUNCTION",
                          "degree": 4, "radius_at_node": 0.02, "depth": float(center[0]),
                          "incident_dirs": [], "angle_descriptor": [0.0] * 12,
                          "material_at_node": "UNK", "confidence": 0.6, "observed": True,
                          "frontier": False, "passover": True})
            for host, ti in hosts:
                hpoly = np.asarray(host["polyline"], float)
                h1 = {**host, "id": host["id"], "v": jid,
                      "polyline": [list(map(float, q)) for q in hpoly[:ti + 1]] + [
                          [float(x) for x in center]]}
                h2 = {**host, "id": eid, "u": jid,
                      "polyline": [[float(x) for x in center]] + [
                          list(map(float, q)) for q in hpoly[ti:]]}
                eid += 1
                for h, sl in ((h1, slice(0, ti + 1)), (h2, slice(ti, None))):
                    for prof in ("radius_profile", "depth_profile") + PROV_PROFILES:
                        if isinstance(host.get(prof), list) and len(host[prof]) == len(hpoly):
                            h[prof] = list(host[prof][sl])
                            h[prof] = h[prof] + [h[prof][-1]] if h is h1 else [h[prof][0]] + h[prof]
                    h["length"] = float(np.sum(np.linalg.norm(
                        np.diff(np.asarray(h["polyline"]), axis=0), axis=1)))
                edges.remove(host)
                edges.extend([h1, h2])
            n_added += 1
        return n_added

    def _add_spurious_long(self, nodes, edges, gt_polys, *, severity, patch_feat):
        """Long false fragments (3-30 cm) from the long library, with a smooth lateral wiggle.

        Attached ones split a real fragment at an interior point and add a degree-3 JUNCTION.
        """
        if self.spurious_long_lib is None or len(self.spurious_long_lib) == 0 \
                or self.count_long_model is None:
            return
        real_edges = [e for e in edges if not e.get("spurious") and len(e.get("polyline", [])) >= 4]
        if not real_edges:
            return
        mean_cnt = max(0.0, float(self.count_long_model.predict([patch_feat])[0])) \
            * severity * self.cnt_scale_long
        if self.attach_rate is None:                     # attachment from the library column
            draws = [None] * int(self.rng.poisson(mean_cnt))
        else:                                            # separate floating and attached draws
            draws = [False] * int(self.rng.poisson(mean_cnt)) \
                + [True] * int(self.rng.poisson(self.attach_rate * severity))
        if not draws:
            return
        nid = max((n["id"] for n in nodes), default=-1) + 1
        eid = max((e["id"] for e in edges), default=-1) + 1

        def _node(kd, pp, r, kind="ENDPOINT", deg=1):
            return {"id": kd, "pos": list(map(float, pp)), "node_kind": kind, "degree": deg,
                    "radius_at_node": float(r), "depth": float(pp[0]), "incident_dirs": [],
                    "angle_descriptor": [0.0] * 12, "material_at_node": "UNK",
                    "confidence": 0.3, "observed": True, "frontier": False, "spurious": True}

        dens = self._dense_polys(gt_polys)
        if not real_edges:
            # no host left (small map with heavy dropout)
            return
        for forced in draws:
            if not real_edges:
                break        # hosts are consumed by splitting
            row = self.spurious_long_lib[self.rng.integers(len(self.spurious_long_lib))]
            offset, length, radius, rel_angle, attached, dz = [float(x) for x in row[:6]]
            d1t = float(row[6]) if len(row) > 6 else None
            length = float(np.clip(length, 0.03, 0.30))
            radius = float(np.clip(radius, 0.005, 0.06))
            do_attach = (self.rng.random() < max(0.1, min(0.9, attached))) \
                if forced is None else forced
            if self.false_depth_weight is not None:
                # tilt host choice by landing depth (host depth, plus dz when floating)
                hz = np.array([np.mean(np.asarray(h["polyline"], float)[:, 0]) for h in real_edges])
                wz = self._depth_w(hz + (0.0 if do_attach else dz))
                host = real_edges[int(self.rng.choice(len(real_edges), p=wz / wz.sum()))]
            else:
                host = real_edges[self.rng.integers(len(real_edges))]
            hpoly = np.asarray(host["polyline"], float)
            if len(hpoly) < 4:                                   # short halves are not hosts
                continue
            ti = int(self.rng.integers(1, len(hpoly) - 1))       # interior anchor vertex
            anchor = hpoly[ti]
            kk = min(ti, len(hpoly) - 2)
            t = hpoly[kk + 1] - hpoly[kk]; tn = np.linalg.norm(t)
            t = t / tn if tn > 1e-9 else np.array([0.0, 1.0, 0.0])
            rnd = self.rng.normal(size=3); perp = rnd - t * np.dot(rnd, t)
            perp /= (np.linalg.norm(perp) + 1e-9)
            d = np.cos(rel_angle) * t + np.sin(rel_angle) * perp
            d /= (np.linalg.norm(d) + 1e-9)
            npts = max(3, int(length / 0.03) + 1)
            ts = np.linspace(0.0, length, npts)
            wig = np.cumsum(self.rng.normal(0, 0.004, npts)); wig -= np.linspace(0, wig[-1], npts)

            if do_attach:
                # one end on the host: split it and add a false junction
                start = anchor.copy()
                pts = start[None, :] + ts[:, None] * d[None, :] + wig[:, None] * perp[None, :]
                pts[0] = anchor
                jid = nid; nid += 1
                jn = _node(jid, anchor, radius, kind="JUNCTION", deg=3)
                jn["attached_stub"] = True
                nodes.append(jn)
                h1 = {**host, "id": host["id"], "v": jid,
                      "polyline": [list(map(float, q)) for q in hpoly[:ti + 1]]}
                h2 = {**host, "id": eid, "u": jid,
                      "polyline": [list(map(float, q)) for q in hpoly[ti:]]}
                eid += 1
                for h, sl in ((h1, slice(0, ti + 1)), (h2, slice(ti, None))):
                    for prof in ("radius_profile", "depth_profile") + PROV_PROFILES:
                        if isinstance(host.get(prof), list) and len(host[prof]) == len(hpoly):
                            h[prof] = list(host[prof][sl])
                    h["length"] = float(np.sum(np.linalg.norm(
                        np.diff(np.asarray(h["polyline"]), axis=0), axis=1)))
                edges.remove(host)
                real_edges.remove(host)
                edges.extend([h1, h2])
                real_edges.extend([h for h in (h1, h2) if len(h["polyline"]) >= 4])
                end_id = nid; nid += 1
                nodes.append(_node(end_id, pts[-1], radius))
                u, v = jid, end_id
            else:
                # floating: beside the host at offset and shifted by dz; the direction is
                # chosen by (d0, d1) so gap-type false edges land between pipes
                pk = self._pick_perp(anchor, t, offset, offset, d1t, dens, dz=dz)
                if pk is not None:
                    perp = pk
                    d = np.cos(rel_angle) * t + np.sin(rel_angle) * perp
                    d /= (np.linalg.norm(d) + 1e-9)
                zm, ym, xm = getattr(self, "_box", (0.24, 4.16, 4.16))
                base = anchor + offset * perp
                base[0] = float(np.clip(anchor[0] + dz, 0.01, zm - 0.005))
                pts = base[None, :] + (ts - length / 2)[:, None] * d[None, :] \
                    + wig[:, None] * perp[None, :]
                if (pts[:, 0].max() > zm or pts[:, 0].min() < 0
                        or pts[:, 1].max() > ym or pts[:, 1].min() < 0
                        or pts[:, 2].max() > xm or pts[:, 2].min() < 0):
                    continue                          # outside the box
                a_id, b_id = nid, nid + 1; nid += 2
                nodes.append(_node(a_id, pts[0], radius)); nodes.append(_node(b_id, pts[-1], radius))
                u, v = a_id, b_id
            edges.append({"id": eid, "u": u, "v": v, "exists": True,
                          "polyline": [list(map(float, q)) for q in pts],
                          "radius_profile": [radius] * len(pts),
                          "depth_profile": [float(q[0]) for q in pts], "material": "UNK",
                          "length": length, "curvature_max": 0.0, "parallel_group": -1,
                          "confidence": 0.3, "observed": True, "frontier": False,
                          "spurious": True, "spurious_long": True})
            eid += 1

    def _add_spurious(self, nodes, edges, gt_polys, *, severity, patch_feat):
        """Short isolated false edges (<= 3 cm) beside real pipes; learned count, library geometry."""
        polys = [np.asarray(p, float) for p in gt_polys if len(p) >= 2]
        if not polys or self.spurious_lib is None or len(self.spurious_lib) == 0:
            return
        mean_cnt = max(0.0, float(self.count_model.predict([patch_feat])[0])) \
            * severity * self.cnt_scale_short
        n_sp = int(self.rng.poisson(mean_cnt))
        nid = max((n["id"] for n in nodes), default=-1) + 1
        eid = max((e["id"] for e in edges), default=-1) + 1

        def _node(kd, pp, r):
            return {"id": kd, "pos": list(map(float, pp)), "node_kind": "ENDPOINT", "degree": 1,
                    "radius_at_node": r, "depth": float(pp[0]), "incident_dirs": [],
                    "angle_descriptor": [0.0] * 12, "material_at_node": "UNK",
                    "confidence": 0.3, "observed": True, "frontier": False, "spurious": True}

        dens = self._dense_polys(polys)
        # anchor candidates for depth reweighting: all GT vertices, uniform pipe then uniform vertex
        if self.false_depth_weight is not None:
            cand = [(pi, ti) for pi, q in enumerate(polys) for ti in range(len(q))]
            cand_z = np.array([polys[pi][ti, 0] for pi, ti in cand])
            cand_base = np.array([1.0 / len(polys[pi]) for pi, _ in cand])
        for _ in range(n_sp):
            row = self.spurious_lib[self.rng.integers(len(self.spurious_lib))]
            offset, length, radius, rel_angle = [float(x) for x in row[:4]]
            dz = float(row[5]) if len(row) > 6 else None          # 7-column rows: [..., dz, d1]
            d1t = float(row[6]) if len(row) > 6 else None
            length = float(np.clip(length, 0.006, 0.03)); radius = float(np.clip(radius, 0.003, 0.06))
            if self.false_depth_weight is not None:
                wz = cand_base * self._depth_w(cand_z + (dz or 0.0))
                pi, ti = cand[int(self.rng.choice(len(cand), p=wz / wz.sum()))]
                poly = polys[pi]
            else:
                poly = polys[self.rng.integers(len(polys))]
                ti = int(self.rng.integers(len(poly)))
            p = np.asarray(poly[ti], float)
            kk = min(ti, len(poly) - 2); t = poly[kk + 1] - poly[kk]; tn = np.linalg.norm(t)
            t = t / tn if tn > 1e-9 else np.array([0.0, 1.0, 0.0])
            perp = self._pick_perp(p, t, offset, offset, d1t, dens, dz=dz)
            if perp is None:
                rnd = self.rng.normal(size=3); perp = rnd - t * np.dot(rnd, t)
                perp /= (np.linalg.norm(perp) + 1e-9)
            base = p + float(offset) * perp                       # beside a real pipe
            zm, ym, xm = getattr(self, "_box", (0.24, 4.16, 4.16))
            if dz is not None:                                    # pin depth to the measured dz
                base[0] = float(np.clip(p[0] + dz, 0.01, zm - 0.005))
            if not (0 <= base[0] <= zm and 0 <= base[1] <= ym and 0 <= base[2] <= xm):
                continue                                          # outside the box
            d = np.cos(rel_angle) * t + np.sin(rel_angle) * perp; d /= (np.linalg.norm(d) + 1e-9)
            a = base - 0.5 * length * d; b = base + 0.5 * length * d
            nodes.append(_node(nid, a, radius)); nodes.append(_node(nid + 1, b, radius))
            edges.append({"id": eid, "u": nid, "v": nid + 1, "exists": True,
                          "polyline": [a.tolist(), b.tolist()], "radius_profile": [radius, radius],
                          "depth_profile": [float(a[0]), float(b[0])], "material": "UNK",
                          "length": length, "curvature_max": 0.0, "parallel_group": -1,
                          "confidence": 0.3, "observed": True, "frontier": False, "spurious": True})
            nid += 2; eid += 1
