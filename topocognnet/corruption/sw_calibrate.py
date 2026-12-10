"""Recalibrate the Corruption Injector against sliding-window fusion outputs on the training surveys.

Re-mines the false-edge, gap and ghost libraries, refits the count models, tau and min_frag, and
searches the bridging, deformation and rate knobs; the diffusion network is kept as is.
Use the result as EdgeCorruptor(ckpt, params_dir=<out>) and call corrupt() on whole maps.

usage: python -m topocognnet.corruption.sw_calibrate --search
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import joblib
from scipy.spatial import cKDTree

from .align_pred import _resample, _occlusion_of_points, N_PTS
from .edge_corruptor import EdgeCorruptor, clip_edges_to_box, graph_box


def _dense(pl: np.ndarray, step: float = 0.02) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pl, axis=0), axis=1)
    out = [pl[0]]
    for i, L in enumerate(seg):
        n = max(1, int(L / step))
        for k in range(1, n + 1):
            out.append(pl[i] + (k / n) * (pl[i + 1] - pl[i]))
    return np.asarray(out)


def _nearest_frame(pt, gt_polys):
    """(d0, d1, nearest tangent, nearest z); d1 is the distance to the second-nearest pipe.

    Most observed false edges sit between two pipes, which d0 alone cannot capture.
    """
    dists, tang, zn = [], np.array([0.0, 1.0, 0.0]), 0.0
    best = 1e9
    for q in gt_polys:
        if len(q) < 2:
            continue
        d = np.linalg.norm(q - pt, axis=1); j = int(d.argmin())
        dists.append(float(d[j]))
        if d[j] < best:
            best = float(d[j])
            k = min(j, len(q) - 2)
            t = q[k + 1] - q[k]; n = np.linalg.norm(t)
            tang = t / n if n > 1e-9 else tang
            zn = float(q[j, 0])
    dists.sort()
    d0 = dists[0] if dists else 1e9
    d1 = dists[1] if len(dists) > 1 else 9.0
    return d0, d1, tang, zn


def _junc(nodes):
    return np.array([n["pos"] for n in nodes
                     if str(n.get("node_kind", "")).upper() == "JUNCTION"], float).reshape(-1, 3)


def _greedy_match(a: np.ndarray, b: np.ndarray, thr: float) -> int:
    """Number of one-to-one greedy nearest matches within thr."""
    if not len(a) or not len(b):
        return 0
    D = np.linalg.norm(a[:, None] - b[None, :], axis=-1)
    order = np.dstack(np.unravel_index(np.argsort(D, axis=None), D.shape))[0]
    ua, ub, m = set(), set(), 0
    for i, j in order:
        if D[i, j] > thr:
            break
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); m += 1
    return m


def audit_map(pred: dict, gt: dict, *, tol: float = 0.03, match_frac: float = 0.6):
    """Split predicted edges into matched and false by the share of points within tol of GT.

    GT is clipped to the observable box first so halo segments never count as missed.
    """
    box = graph_box(gt)
    gt_edges = clip_edges_to_box(gt["edges"], box)
    gt_polys = [np.asarray(e["polyline"], float) for e in gt_edges
                if len(e.get("polyline") or []) >= 2]
    gt_pts = np.vstack([_dense(p) for p in gt_polys])
    tree = cKDTree(gt_pts)
    gt_nodes = np.array([n["pos"] for n in gt["nodes"]], float).reshape(-1, 3)

    matched_len, false_rows, pred_pts, pred_len = [], [], [], []
    match_dev, match_turn, ghost_edges = [], [], []
    ghostlike = 0
    for e in pred.get("edges", []):
        pl = np.asarray(e["polyline"], float)
        if len(pl) < 2:
            continue
        dp = _dense(pl)
        pred_pts.append(dp)
        L = float(np.sum(np.linalg.norm(np.diff(pl, axis=0), axis=1)))
        pred_len.append(L)
        dd = tree.query(dp)[0]
        frac = float(np.mean(dd <= tol))
        if frac >= match_frac:
            matched_len.append(L)
            match_dev += dd.tolist()                 # wav: offset of matched points from GT
            if L >= 0.3:                             # curv: mean turn per vertex at 5 cm spacing (deg)
                rp = _dense(pl, 0.05)
                if len(rp) >= 3:
                    v = np.diff(rp, axis=0)
                    n = np.linalg.norm(v, axis=1)
                    ok = (n[:-1] > 1e-9) & (n[1:] > 1e-9)
                    if ok.any():
                        cosang = np.clip(np.sum(v[:-1] * v[1:], axis=1)[ok]
                                         / (n[:-1] * n[1:])[ok], -1, 1)
                        match_turn.append(float(np.degrees(np.arccos(cosang)).mean()))
            continue
        mid = pl.mean(0)
        d0, d1, tang, zn = _nearest_frame(mid, gt_polys)
        dirv = pl[-1] - pl[0]; dn = float(np.linalg.norm(dirv))
        rel = float(np.arccos(np.clip(abs(np.dot(dirv / (dn + 1e-9), tang)), 0, 1)))
        att = 0.0
        if len(gt_nodes):
            de = min(np.min(np.linalg.norm(gt_nodes - pl[0], axis=1)),
                     np.min(np.linalg.norm(gt_nodes - pl[-1], axis=1)))
            att = 1.0 if de < 0.03 else 0.0
        radius = float(np.mean(e.get("radius_profile") or [0.01]))
        dz = float(mid[0] - zn)
        is_ghost = 1.0 if (rel < 0.52 and dz > 0.04) else 0.0
        false_rows.append([d0, L, radius, rel, att, dz, d1, is_ghost])
        ghostlike += int(is_ghost)
        if is_ghost:
            ghost_edges.append((pl, radius))

    fr = np.asarray(false_rows, np.float32).reshape(-1, 8)
    pj, gj = _junc(pred.get("nodes", [])), _junc(gt.get("nodes", []))
    fj = len(pj) - _greedy_match(pj, gj, 0.30)
    # Coverage and missing parts: interior gaps (interior=1), gaps reaching a pipe end
    # (interior=0), and whole-pipe dropouts (>60% unseen, depth only, unrecoverable).
    cov, gap_rows, drop_depths, smallgaps = 0.0, [], [], []
    if pred_pts:
        ptree = cKDTree(np.vstack(pred_pts))
        covered_all = []
        for q in gt_polys:
            dp = _dense(q)
            m = ptree.query(dp)[0] <= tol
            covered_all.append(m)
            if float(np.mean(~m)) > 0.60:
                drop_depths.append(float(dp[:, 0].mean()))
                continue
            k = 0
            while k < len(m):
                if m[k]:
                    k += 1; continue
                j = k
                while j < len(m) and not m[j]:
                    j += 1
                run_len = (j - k) * 0.02
                if run_len >= 0.10:
                    interior = 1.0 if (k > 0 and j < len(m)) else 0.0
                    gap_rows.append([run_len, float(dp[k:j, 0].mean()), interior])
                elif run_len >= 0.02:
                    smallgaps.append(run_len)        # 2-10 cm gaps
                k = j
        cov = float(np.mean(np.concatenate(covered_all)))
    # ghost-like edges are counted only under ghostlike, not long_false
    nonghost = fr[fr[:, 7] < 0.5] if len(fr) else fr
    return {"frag": len(matched_len),
            "len_med": float(np.median(matched_len)) if matched_len else 0.0,
            "false": len(fr), "false_len_med": float(np.median(fr[:, 1])) if len(fr) else 0.0,
            "false_mid": int(((nonghost[:, 1] > 0.03) & (nonghost[:, 1] <= 0.30)).sum())
                if len(nonghost) else 0,
            "long_false": int(((fr[:, 1] > 0.10) & (fr[:, 7] < 0.5)).sum()) if len(fr) else 0,
            "ghostlike": ghostlike, "false_junc": fj, "cov": cov,
            "miss": len(gap_rows), "gap_rows": gap_rows,
            "edge_drop": len(drop_depths), "drop_depths": drop_depths,
            "wav": float(np.median(match_dev)) if match_dev else 0.0,
            "curv": float(np.median(match_turn)) if match_turn else 0.0,
            "d1_med": float(np.median(nonghost[:, 6])) if len(nonghost) else 0.0,
            "sgap_med": float(np.median(smallgaps)) if smallgaps else 0.0,
            "smallgaps": smallgaps,
            "ghost_bundles": _mine_bundles(ghost_edges, gt_polys),
            "false_rows": fr, "pred_nn": _node_nn(pred), "pred_len": pred_len}


def _mine_bundles(ghost_edges, gt_polys):
    """Group ghost-like edges by nearest host; per bundle [lat, dz, rad, frag len, gap, span frac, n frags]."""
    if not ghost_edges:
        return []
    groups = {}
    for pl, rad in ghost_edges:
        mid = np.asarray(pl, float).mean(0)
        d = [float(np.min(np.linalg.norm(q - mid, axis=1))) if len(q) else 9.0
             for q in gt_polys]
        groups.setdefault(int(np.argmin(d)), []).append((np.asarray(pl, float), rad))
    rows = []
    for hi, items in groups.items():
        host = gt_polys[hi]
        u = host[-1] - host[0]; L = float(np.linalg.norm(u))
        if L < 0.2:
            continue
        u = u / L
        projs, lats, dzs, lens, rads = [], [], [], [], []
        for pl, rad in items:
            mid = pl.mean(0); rel = mid - host[0]
            proj = float(np.dot(rel, u))
            lats.append(float(np.linalg.norm((rel - proj * u)[1:])))
            j = int(np.argmin(np.linalg.norm(host - mid, axis=1)))
            dzs.append(float(mid[0] - host[j, 0]))
            projs.append(proj)
            lens.append(float(np.linalg.norm(pl[-1] - pl[0]))); rads.append(float(rad))
        projs = np.sort(np.asarray(projs)); flen = float(np.mean(lens))
        gaps = (np.diff(projs) - flen) if len(projs) > 1 else np.array([])
        gaps = gaps[gaps > 0.01]
        span = float(projs.max() - projs.min() + flen) / max(L, 1e-6)
        rows.append([float(np.median(lats)), float(np.median(dzs)), float(np.median(rads)),
                     float(np.median(lens)), float(np.median(gaps)) if len(gaps) else 0.07,
                     float(min(1.0, span)), float(len(items))])
    return rows


def _node_nn(g):
    xyz = np.array([n["pos"] for n in g.get("nodes", [])], float).reshape(-1, 3)
    if len(xyz) < 2:
        return []
    dd, _ = cKDTree(xyz).query(xyz, k=2)
    return dd[:, 1].tolist()


def map_feats(gt: dict):
    """Map features [occ_mean, n_edges, depth_mean], computed as in corrupt()."""
    gt_polys = [np.asarray(e["polyline"], float)
                for e in clip_edges_to_box(gt["edges"], graph_box(gt))
                if len(e.get("polyline") or []) >= 2]
    occs, deps = [], []
    for i, q in enumerate(gt_polys):
        gp = _resample(q, N_PTS)
        occs.append(_occlusion_of_points(gp, gt_polys, i)); deps.append(float(gp[:, 0].mean()))
    return [float(np.mean(occs)) if occs else 0.0, float(len(gt_polys)),
            float(np.mean(deps)) if deps else 0.1]


_KEYS = ["frag", "len_med", "false", "false_mid", "long_false", "ghostlike", "false_junc",
         "cov", "miss", "edge_drop", "wav", "curv", "d1_med", "sgap_med"]


def agg(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in _KEYS}


def corrupt_and_audit(corruptor, gts, *, severity=1.0, seed=0, want_flags=False):
    """Corrupt and audit each GT; want_flags also returns per-source counts from the injection flags."""
    rows, fl = [], {"inj_short": 0, "float_long": 0, "float_long10": 0, "ghost_e": 0,
                    "pass_j": 0, "att_j": 0}
    for i, gt in enumerate(gts):
        corruptor.rng = np.random.default_rng(seed + i)
        noisy, _ = corruptor.corrupt(gt, severity=severity)
        rows.append(audit_map(noisy, gt))
        if want_flags:
            att_ids = {n["id"] for n in noisy["nodes"] if n.get("attached_stub")}
            for e in noisy["edges"]:
                if e.get("ghost"):
                    fl["ghost_e"] += 1
                elif e.get("spurious_long"):
                    if e["u"] in att_ids or e["v"] in att_ids:
                        continue                        # attached stubs are counted in att_j
                    fl["float_long"] += 1
                    if e.get("length", 0) > 0.10:
                        fl["float_long10"] += 1
                elif e.get("spurious"):
                    fl["inj_short"] += 1
            fl["pass_j"] += sum(1 for n in noisy["nodes"] if n.get("passover"))
            fl["att_j"] += len(att_ids)
    m = agg(rows)
    if not want_flags:
        return m
    return m, {k: v / max(len(gts), 1) for k, v in fl.items()}


def _table(tgt, got, title):
    """Pass within +-30%, or within 0.8 per map for rare items."""
    print(f"\n== {title} ==")
    print(f"{'metric':<12}{'sw target':>10}{'corruption':>12}{'ratio':>8}")
    ok = True
    for k in _KEYS:
        t, g = tgt[k], got[k]
        r = g / t if t > 1e-9 else float("inf") if g > 1e-9 else 1.0
        passed = 0.7 <= r <= 1.3 or abs(g - t) < 0.8
        mark = "" if passed else "  <-- out of range"
        ok = ok and passed
        print(f"{k:<12}{t:>10.3f}{g:>12.3f}{r:>8.2f}{mark}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=Path("runs/sw_graphs"))
    ap.add_argument("--dataset", type=Path, default=Path("data/maps"))
    ap.add_argument("--ckpt", type=Path,
                    default=Path("runs/corruption/edge_diffusion.pt"))
    ap.add_argument("--out", type=Path,
                    default=Path("runs/corruption/params"))
    ap.add_argument("--calib-from", type=int, default=25, help="maps from this index on calibrate, earlier ones are held out")
    ap.add_argument("--fit-maps", type=int, default=10, help="calibration maps used in the knob search")
    ap.add_argument("--search", action="store_true", help="closed-loop knob search")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    maps = sorted(p for p in args.dataset.iterdir() if p.name.startswith("map_"))
    calib, hold = maps[args.calib_from:], maps[:args.calib_from]

    def load(mp):
        gt = json.loads((mp / "gt_graph.json").read_text())
        sw = json.loads((args.pred / f"{mp.name}.json").read_text())
        return gt, sw

    # 1. audit calibration maps: targets, libraries, tau/min_frag, per-map counts
    rows, X, y_short, y_long = [], [], [], []
    lib_s, lib_l, gap_lib, drop_lib, nn, plen = [], [], [], [], [], []
    sgap_lib, gh_lib = [], []
    gts_calib = []
    for mp in calib:
        gt, sw = load(mp)
        gts_calib.append(gt)
        r = audit_map(sw, gt)
        rows.append(r)
        fr = r["false_rows"]
        fr = fr[fr[:, 7] < 0.5]                      # ghost-like edges belong to the ghost injector
        short = fr[fr[:, 1] <= 0.03]; lng = fr[(fr[:, 1] > 0.03) & (fr[:, 1] <= 0.30)]
        # rows [d0, len, radius, rel, att, dz, d1]; d1 lets the injector place edges between pipes
        lib_s += short[:, [0, 1, 2, 3, 4, 5, 6]].tolist()
        lib_l += lng[:, [0, 1, 2, 3, 4, 5, 6]].tolist()
        gap_lib += r["gap_rows"]
        drop_lib += r["drop_depths"]
        sgap_lib += r["smallgaps"]
        gh_lib += r["ghost_bundles"]
        X.append(map_feats(gt)); y_short.append(len(short)); y_long.append(len(lng))
        nn += r["pred_nn"]; plen += r["pred_len"]
    tgt = agg(rows)
    tau = float(np.percentile(nn, 3)) if nn else 0.02
    min_frag = float(np.percentile(plen, 3)) if plen else 0.02
    print(f"[sw target | {len(calib)} maps] " + " ".join(f"{k}={tgt[k]:.2f}" for k in _KEYS))
    print(f"[sw] tau={tau*1000:.0f}mm min_frag={min_frag*100:.1f}cm "
          f"false lib: short={len(lib_s)} long={len(lib_l)} gap lib={len(gap_lib)}")

    # 2. per-map count models (Poisson regression; too few maps for boosting)
    from sklearn.linear_model import PoissonRegressor
    X = np.asarray(X, np.float32)
    cnt_s = PoissonRegressor(alpha=1.0, max_iter=500).fit(X, np.asarray(y_short, float))
    cnt_l = PoissonRegressor(alpha=1.0, max_iter=500).fit(X, np.asarray(y_long, float))

    # 3. write parameters with initial knob values
    args.out.mkdir(parents=True, exist_ok=True)
    old = np.load(args.ckpt.parent / "corruption_params.npz", allow_pickle=True)
    lib_s_arr = np.asarray(lib_s, np.float32).reshape(-1, 7)
    if len(lib_s_arr) < 30:            # too few short false edges: reuse the previous geometry
        lib_s_arr = np.asarray(old["spurious_lib"], np.float32)
        print(f"[lib] short false-edge library too small (<30), using previous geometry n={len(lib_s_arr)}")
    params = dict(spurious_lib=lib_s_arr,
                  spurious_long_lib=np.asarray(lib_l, np.float32).reshape(-1, 7),
                  gap_lib=np.asarray(gap_lib, np.float32).reshape(-1, 3),
                  gap_rate=float(tgt["miss"]),
                  drop_lib=np.asarray(drop_lib, np.float32).reshape(-1),
                  edge_drop_rate=float(tgt["edge_drop"]),
                  smallgap_lib=np.asarray(sgap_lib, np.float32).reshape(-1),
                  ghost_lib=np.asarray(gh_lib, np.float32).reshape(-1, 7),
                  tau=tau, min_frag=min_frag,
                  bridge_len=0.25, bridge_p=0.0, ghost_p_bundle=0.35,
                  lib_cols=np.array(["offset", "length", "radius", "rel_angle", "attached", "d1"]),
                  patch_cols=np.array(["occ_mean", "n_edges", "depth_mean"]))
    np.savez_compressed(args.out / "corruption_params.npz", **params)
    joblib.dump(cnt_s, args.out / "spurious_count.joblib")
    joblib.dump(cnt_l, args.out / "spurious_long_count.joblib")

    corr = EdgeCorruptor(args.ckpt, params_dir=args.out, seed=args.seed)
    fit_gts = gts_calib[:args.fit_maps]
    fit_tgt = agg(rows[:args.fit_maps])

    # 4. closed-loop search
    if args.search:
        # bridging: p_small for breaks < 10 cm sets the fragment count; long observed gaps come
        # from the gap library, so p_long is near 1
        corr.bridge_len = 0.10
        best, best_obj = (0.85, 1.0), 1e9
        for bps in (0.5, 0.7, 0.85, 0.95):
            for bpl in (0.95, 1.0):
                corr.bridge_p, corr.bridge_p_long = bps, bpl
                got = corrupt_and_audit(corr, fit_gts, seed=args.seed)
                obj = (abs(got["frag"] - fit_tgt["frag"]) / max(fit_tgt["frag"], 1)
                       + abs(got["cov"] - fit_tgt["cov"]) / max(fit_tgt["cov"], 1e-3)
                       + 0.5 * abs(got["len_med"] - fit_tgt["len_med"]) / max(fit_tgt["len_med"], 1e-3)
                       + abs(got["miss"] - fit_tgt["miss"]) / max(fit_tgt["miss"], 0.5))
                print(f"  p_small={bps:.2f} p_long={bpl:.2f} -> frag={got['frag']:.1f} "
                      f"miss={got['miss']:.1f} cov={got['cov']:.3f} "
                      f"len_med={got['len_med']:.2f} obj={obj:.3f}")
                if obj < best_obj:
                    best, best_obj = (bps, bpl), obj
        corr.bridge_p, corr.bridge_p_long = best
        print(f"[bridge] chosen p_small={best[0]} p_long={best[1]}")

        # deformation scale: match lateral offset (wav) and turn per vertex (curv)
        best_ds, best_obj = 1.0, 1e9
        for ds in (1.0, 0.8, 0.65, 0.5):
            corr.disp_scale = ds
            got = corrupt_and_audit(corr, fit_gts, seed=args.seed + 300)
            obj = (abs(got["wav"] - fit_tgt["wav"]) / max(fit_tgt["wav"], 1e-3)
                   + abs(got["curv"] - fit_tgt["curv"]) / max(fit_tgt["curv"], 1e-3))
            print(f"  disp_scale={ds:.2f} -> wav={got['wav']*1000:.1f}mm "
                  f"curv={got['curv']:.2f}deg obj={obj:.3f}")
            if obj < best_obj:
                best_ds, best_obj = ds, obj
        corr.disp_scale = best_ds
        print(f"[disp] chosen disp_scale={best_ds}")

        # Ghost target is a trimmed mean: the heavy tail across maps comes from echo
        # strength, which the graph does not show.
        g_sorted = sorted(r["ghostlike"] for r in rows)
        g_trim = float(np.mean(g_sorted[: max(1, int(len(g_sorted) * 0.85))]))
        # false-junction target: trimmed mean, split 83% attached stubs / 17% crossing welds
        fj_sorted = sorted(r["false_junc"] for r in rows)
        fj_trim = float(np.mean(fj_sorted[: max(1, int(len(fj_sorted) * 0.8))]))
        print(f"[fj] trimmed target={fj_trim:.2f}/map (mean {tgt['false_junc']:.2f})")
        tgt_att = fj_trim * 0.83
        tgt_pass = fj_trim * 0.17

        # The five knobs interact, so they are updated jointly by damped multiplicative iteration.
        corr.ghost_p, corr.attach_rate, corr.p_passover = 0.35, 1.0, 0.3
        corr.cnt_scale_short = corr.cnt_scale_long = 1.0

        def adj(cur, need, meas, hi, damp=0.55):
            # floors let a knob that hit zero recover later
            v = max(cur, 0.05) * (max(need, 0.0) / max(meas, 0.1)) ** damp
            return float(np.clip(v, 0.02, hi))

        hist = []
        for it in range(8):
            m, f = corrupt_and_audit(corr, fit_gts, seed=args.seed + 500 + it, want_flags=True)
            corr.ghost_p = adj(corr.ghost_p, g_trim, m["ghostlike"], 0.35)
            corr.attach_rate = adj(corr.attach_rate, tgt_att, f["att_j"], 4.0)
            corr.p_passover = adj(corr.p_passover, tgt_pass, f["pass_j"], 1.0)
            # floating long false edges target the 3-30 cm band (observed median length is 5.5 cm)
            corr.cnt_scale_long = adj(corr.cnt_scale_long,
                                      tgt["false_mid"] - (m["false_mid"] - f["float_long"]),
                                      f["float_long"], 3.0)
            corr.cnt_scale_short = adj(corr.cnt_scale_short,
                                       tgt["false"] - (m["false"] - f["inj_short"]),
                                       f["inj_short"], 3.0)
            hist.append((corr.ghost_p, corr.attach_rate, corr.p_passover,
                         corr.cnt_scale_short, corr.cnt_scale_long))
            print(f"[iter{it}] false={m['false']:.1f}/{tgt['false']:.1f} "
                  f"mid={m['false_mid']:.1f}/{tgt['false_mid']:.1f} "
                  f"ghost={m['ghostlike']:.2f}/{g_trim:.2f} fj={m['false_junc']:.2f} -> "
                  f"ghost_p={corr.ghost_p:.2f} att={corr.attach_rate:.2f} "
                  f"pass={corr.p_passover:.2f} cs={corr.cnt_scale_short:.2f} "
                  f"cl={corr.cnt_scale_long:.2f}")
        # the iteration oscillates: score the last iterates and their mean, keep the best
        cands = hist[-4:] + [tuple(np.asarray(hist[-3:], float).mean(0))]
        best_c, best_o = cands[-1], 1e9
        for ci, c in enumerate(cands):
            corr.ghost_p, corr.attach_rate, corr.p_passover, \
                corr.cnt_scale_short, corr.cnt_scale_long = [float(x) for x in c]
            m1 = corrupt_and_audit(corr, fit_gts, seed=args.seed + 900)
            m2 = corrupt_and_audit(corr, fit_gts, seed=args.seed + 950)
            m = {k: (m1[k] + m2[k]) / 2 for k in _KEYS}
            tv = {**tgt, "ghostlike": g_trim, "false_junc": fj_trim}
            o = sum(abs(m[k] - tv[k]) / max(tv[k], 0.5) for k in _KEYS)
            print(f"[cand{ci}] obj={o:.3f} " + " ".join(
                f"{k}={m[k]:.2f}" for k in ("false", "false_mid", "false_junc", "ghostlike")))
            if o < best_o:
                best_c, best_o = c, o
        corr.ghost_p, corr.attach_rate, corr.p_passover, \
            corr.cnt_scale_short, corr.cnt_scale_long = [float(x) for x in best_c]
        print(f"[best] ghost_p={corr.ghost_p:.2f} att={corr.attach_rate:.2f} "
              f"pass={corr.p_passover:.2f} cs={corr.cnt_scale_short:.2f} "
              f"cl={corr.cnt_scale_long:.2f}")

        params.update(bridge_len=corr.bridge_len, bridge_p=corr.bridge_p,
                      bridge_p_long=corr.bridge_p_long,
                      ghost_p_bundle=corr.ghost_p, cnt_scale_short=corr.cnt_scale_short,
                      cnt_scale_long=corr.cnt_scale_long, p_passover=corr.p_passover,
                      attach_rate=corr.attach_rate, disp_scale=corr.disp_scale)
        np.savez_compressed(args.out / "corruption_params.npz", **params)

    # 5. check calibration and held-out maps (+-30%, ghost against the trimmed target), then severity
    def _trim85(vals):
        sv = sorted(vals)
        return float(np.mean(sv[: max(1, int(len(sv) * 0.85))]))

    tgt_t = {**tgt, "ghostlike": _trim85([r["ghostlike"] for r in rows])}
    _table(tgt_t, corrupt_and_audit(corr, gts_calib, seed=args.seed + 1000),
           "calibration (in-sample; ghost = trimmed target)")
    hold_rows, hold_gts = [], []
    for mp in hold:
        gt, sw = load(mp)
        hold_gts.append(gt); hold_rows.append(audit_map(sw, gt))
    hold_tgt = {**agg(hold_rows), "ghostlike": _trim85([r["ghostlike"] for r in hold_rows])}
    ok = _table(hold_tgt, corrupt_and_audit(corr, hold_gts, seed=args.seed + 2000),
                "holdout (map_000-%02d; ghost = trimmed target)" % (args.calib_from - 1))
    for s in (0.7, 1.5, 2.0):
        g = corrupt_and_audit(corr, hold_gts[:8], severity=s, seed=args.seed + 3000)
        print(f"[severity {s}] frag={g['frag']:.1f} false={g['false']:.1f} "
              f"ghost={g['ghostlike']:.1f} cov={g['cov']:.3f}")
    print(f"\n[done] params -> {args.out}  holdout +-30%: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
