"""Build the ghost geometry library for the Corruption Injector from predicted surveys.

Measures each false edge on held-out maps relative to its parent GT pipe (lat, dz, angle, len_ratio,
category) and sets injection rates and thinning probabilities used by ghost.add_ghost_echoes.

usage: python -m topocognnet.corruption.ghost_calibrate [--pool POOL.pkl] [--n-items 300] [--compare-pool X.pkl]
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .edge_corruptor import clip_edges_to_box, graph_box
from .ghost import (GTIndex, LEN_EDGES, CATS, CAT_CN, BELOW_LAT, BELOW_DZ, PAR_LAT, PAR_DZ,
                    DZ_BIN_EDGES, LEN_SPLIT, joint_bin, _is_floating_false)

# calibration maps, held out from Patch Reconstructor training; never add test maps here
CALIB_MAPS = [f"map_env1_{i:03d}" for i in range(12, 20)] + [f"map_env2_{i:03d}" for i in range(45, 60)]
import os as _os
if _os.environ.get("CALIB_MAPS"):          # file with one map name per line
    CALIB_MAPS = [l.strip() for l in open(_os.environ["CALIB_MAPS"]) if l.strip()]
    print(f"[calib] CALIB_MAPS override: {len(CALIB_MAPS)} maps")
SW = Path("runs/sw/reconstructor/train/attr")        # skeleton graphs with radius profiles
MAPS = Path("data/maps")
OUT_DIR = Path(__file__).resolve().parent
DEFAULT_LIB = Path("runs/corruption/ghost_lib.npz")

def false_rows(edges, idx: GTIndex, map_name="", nodes=None):
    """Geometry rows for false edges; removable marks floating spurious edges that may be thinned."""
    node_of = {n["id"]: n for n in (nodes or [])}
    rows = []
    for e in edges:
        pl = np.asarray(e.get("polyline") or [], float)
        if len(pl) < 2:
            continue
        lab, gf = idx.label(pl)
        if lab != "false":
            continue
        g = idx.geom(pl)
        if g is None:
            continue
        g.update({"map": map_name, "gt_frac": gf,
                  "ghost": bool(e.get("ghost", False)), "spurious": bool(e.get("spurious", False)),
                  "spurious_long": bool(e.get("spurious_long", False)),
                  "removable": _is_floating_false(e, node_of) if node_of else False})
        rows.append(g)
    return rows


def load_survey(M: str, sw=None):
    sk = Path(sw or SW) / f"{M}_skelgraph.json"; gtf = MAPS / M / "gt_graph.json"
    if not (sk.exists() and gtf.exists()):
        return None
    g = json.loads(sk.read_text()); gt = json.loads(gtf.read_text())
    full = [e["polyline"] for e in gt["edges"] if len(e.get("polyline") or []) >= 2]
    box = [e["polyline"] for e in clip_edges_to_box(gt["edges"], graph_box(gt))]
    return g, GTIndex(box, full)


def build_calib_rows(sw=None):
    rows, per_map = [], []
    for M in CALIB_MAPS:
        r = load_survey(M, sw)
        if r is None:
            print("missing files, skipping", M); continue
        g, idx = r
        fr = false_rows(g["edges"], idx, M)
        rows += fr
        cnt = np.bincount([x["cat"] for x in fr], minlength=3)
        per_map.append({"map": M, "gt_len": idx.total_len(), "n_false": len(fr), "cnt": cnt,
                        "n_edges": len(g["edges"])})
        print(f"{M}: edges {len(g['edges'])}, false {len(fr)} (below/parallel/other {cnt.tolist()}), "
              f"GT in box {idx.total_len():.1f}m", flush=True)
    return rows, per_map


def synth_rows(pool, n_items, only_nonghost=False):
    d = pickle.load(open(pool, "rb"))
    rows, per_item = [], []
    for it in d["train"][:n_items]:
        clean = [np.asarray(pl, float) for pl, _ in it["clean"] if len(pl) >= 2]
        noisy = it["noisy"]
        gd = {"edges": [{"polyline": p.tolist(), "u": -1, "v": -1, "radius_profile": [0.02]}
                        for p in clean], "metadata": noisy.get("metadata") or {}}
        box = [e["polyline"] for e in clip_edges_to_box(gd["edges"], graph_box(gd))]
        idx = GTIndex(box, clean)
        edges = noisy["edges"]
        if only_nonghost:
            edges = [e for e in edges if not e.get("ghost")]
        fr = false_rows(edges, idx, noisy.get("graph_id", ""), nodes=noisy.get("nodes"))
        rows += fr
        per_item.append({"gt_len": idx.total_len(), "n_false": len(fr),
                         "cnt": np.bincount([x["cat"] for x in fr], minlength=3),
                         "cnt_rm": np.bincount([x["cat"] for x in fr if x["removable"]], minlength=3)})
    return rows, per_item


def q(v, ps=(25, 50, 75)):
    v = np.asarray(v, float)
    return tuple(float(np.percentile(v, p)) for p in ps) if len(v) else (np.nan,) * len(ps)


def rates(per):
    """False edges per metre of GT pipe, per category (pooled counts / pooled GT length)."""
    gl = sum(p["gt_len"] for p in per)
    cnt = np.sum([p["cnt"] for p in per], axis=0) if per else np.zeros(3)
    return cnt / max(gl, 1e-9), gl, cnt


def summarize(rows, per, title):
    """Print geometry statistics; returns a dict for comparison."""
    lat = np.array([r["lat"] for r in rows]); dz = np.array([r["dz"] for r in rows])
    L = np.array([r["length"] for r in rows]); cat = np.array([r["cat"] for r in rows])
    ang = np.degrees([r["angle"] for r in rows])
    rt, gl, cnt = rates(per)
    out = {"n": len(rows), "lat_q": q(lat), "dz_q": q(dz), "len_q": q(L), "ang_q": q(ang),
           "share": np.bincount(cat, minlength=3) / max(len(cat), 1),
           "share_long": (np.bincount(cat[L > 0.20], minlength=3) / max((L > 0.20).sum(), 1)),
           "n_long": int((L > 0.20).sum()), "rate": rt, "gt_len": gl, "rate_total": rt.sum()}
    print(f"\n==== {title}: false n={len(rows)}, GT in box {gl:.1f}m, false per m {rt.sum():.3f} ====")
    print(f"  lateral offset p25/50/75 = {out['lat_q'][0]*100:.1f}/{out['lat_q'][1]*100:.1f}/{out['lat_q'][2]*100:.1f} cm")
    print(f"  depth offset (parent - edge) p25/50/75 = {out['dz_q'][0]*100:+.1f}/{out['dz_q'][1]*100:+.1f}/{out['dz_q'][2]*100:+.1f} cm")
    print(f"  length p25/50/75 = {out['len_q'][0]*100:.1f}/{out['len_q'][1]*100:.1f}/{out['len_q'][2]*100:.1f} cm; "
          f"angle p50 = {out['ang_q'][1]:.1f} deg")
    for c in range(3):
        print(f"  {CAT_CN[c]:6s}: share {out['share'][c]:5.1%} (among long >20cm {out['share_long'][c]:5.1%}, n_long={out['n_long']}) "
              f" per m {rt[c]:.3f}")
    for c in range(3):
        m = cat == c
        if m.any():
            print(f"    {CAT_CN[c]}: lat q50 {q(lat[m])[1]*100:.1f}cm  dz q50 {q(dz[m])[1]*100:+.1f}cm  "
                  f"len q25/50/75 {q(L[m])[0]*100:.0f}/{q(L[m])[1]*100:.0f}/{q(L[m])[2]*100:.0f}cm  "
                  f"ang q50 {q(ang[m])[1]:.0f} deg")
    return out


def compare_table(obs: dict, synth: dict, name="synthetic"):
    """Observed vs synthetic comparison table."""
    def fmt_q(t, s=100, sign=False):
        f = "{:+.1f}" if sign else "{:.1f}"
        return "/".join(f.format(x * s) for x in t)
    lines = [f"{'metric':<22s}{'observed':>22s}{name:>22s}{'diff':>10s}"]
    lines.append(f"{'false n':<22s}{obs['n']:>22d}{synth['n']:>22d}")
    lines.append(f"{'false per m of GT':<22s}{obs['rate_total']:>22.3f}{synth['rate_total']:>22.3f}{synth['rate_total']-obs['rate_total']:>+10.3f}")
    lines.append(f"{'lateral p25/50/75 cm':<22s}{fmt_q(obs['lat_q']):>22s}{fmt_q(synth['lat_q']):>22s}{(synth['lat_q'][1]-obs['lat_q'][1])*100:>+9.1f}")
    lines.append(f"{'dz p25/50/75 cm':<22s}{fmt_q(obs['dz_q'],sign=True):>22s}{fmt_q(synth['dz_q'],sign=True):>22s}{(synth['dz_q'][1]-obs['dz_q'][1])*100:>+9.1f}")
    lines.append(f"{'length p25/50/75 cm':<22s}{fmt_q(obs['len_q']):>22s}{fmt_q(synth['len_q']):>22s}{(synth['len_q'][1]-obs['len_q'][1])*100:>+9.1f}")
    for c in range(3):
        lines.append(f"{CAT_CN[c]+' share':<22s}{obs['share'][c]:>22.1%}{synth['share'][c]:>22.1%}{(synth['share'][c]-obs['share'][c])*100:>+9.1f}pp")
    for c in range(3):
        lines.append(f"{CAT_CN[c]+' share long':<22s}{obs['share_long'][c]:>22.1%}{synth['share_long'][c]:>22.1%}{(synth['share_long'][c]-obs['share_long'][c])*100:>+9.1f}pp")
    for c in range(3):
        lines.append(f"{CAT_CN[c]+' per m':<22s}{obs['rate'][c]:>22.3f}{synth['rate'][c]:>22.3f}{synth['rate'][c]-obs['rate'][c]:>+10.3f}")
    s = "\n".join(lines)
    print("\n" + s)
    return s



def dens(rows, gt_len, only=None):
    """(3, 2B) false edges per metre of GT by category x dz bin x length class; `only` filters rows."""
    D = np.zeros((3, 2 * (len(DZ_BIN_EDGES) - 1)))
    for r in rows:
        if only is not None and not only(r):
            continue
        D[int(r["cat"]), joint_bin(r["dz"], r["length"])] += 1.0
    return D / max(gt_len, 1e-9)


def residual_plan(obs_d, syn_d, rm_d):
    """Per category x dz bin x length class: inject the deficit (inject, W), thin the excess (thin).

    Settling only on category totals would let surpluses and deficits in different bins cancel.
    """
    deficit = np.maximum(0.0, obs_d - syn_d)
    excess = np.maximum(0.0, syn_d - obs_d)
    inject = deficit.sum(axis=1)
    W = np.zeros_like(deficit)
    for c in range(3):
        t = deficit[c].sum()
        W[c] = deficit[c] / t if t > 0 else (obs_d[c] / obs_d[c].sum() if obs_d[c].sum() > 0 else 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        thin = np.where(rm_d > 0, excess / rm_d, 0.0)
    return inject, W, np.clip(np.nan_to_num(thin), 0.0, 1.0)

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", default="runs/refiner/reconstructor/pool_synth.pkl",
                    help="pool used to subtract false edges already made by non-ghost injectors")
    ap.add_argument("--n-items", type=int, default=300)
    ap.add_argument("--compare-pool", default=None, help="only print observed vs this pool, do not write the library")
    ap.add_argument("--npz", default=str(DEFAULT_LIB))
    ap.add_argument("--sw", default=str(SW), help="skeleton graph dir")
    args = ap.parse_args()

    print(f"[ghost_calibrate] sw={args.sw} -> {args.npz}", flush=True)
    rows, per = build_calib_rows(args.sw)
    obs = summarize(rows, per, "predicted surveys")

    if args.compare_pool:
        srows, sper = synth_rows(args.compare_pool, args.n_items)
        syn = summarize(srows, sper, f"synthetic {Path(args.compare_pool).name} first {args.n_items} items")
        compare_table(obs, syn, Path(args.compare_pool).name)
        return

    obs_d = dens(rows, obs["gt_len"])
    inject, W, thin = residual_plan(obs_d, np.zeros_like(obs_d), np.zeros_like(obs_d))
    syn_ng = None
    if args.pool and Path(args.pool).exists():
        srows, sper = synth_rows(args.pool, args.n_items, only_nonghost=True)
        syn_ng = summarize(srows, sper, f"synthetic (non-ghost injectors) {Path(args.pool).name} first {args.n_items} items")
        srows_all, sper_all = synth_rows(args.pool, args.n_items)
        syn_all = summarize(srows_all, sper_all, f"synthetic (all) {Path(args.pool).name} first {args.n_items} items")
        compare_table(obs, syn_all, "synthetic (old)")
        gl = sum(p["gt_len"] for p in sper)
        syn_d = dens(srows, gl)
        rm_d = dens(srows, gl, only=lambda r: r["removable"])
        inject, W, thin = residual_plan(obs_d, syn_d, rm_d)
        print("\n  per category x dz bin x length class (dz bin edges cm", np.round(DZ_BIN_EDGES[1:-1] * 100, 0),
              f"; long >={LEN_SPLIT*100:.0f}cm):")
        for c in range(3):
            for L in (0, 1):
                sl = slice(L, None, 2)
                print(f"    {CAT_CN[c]} {'long' if L else 'short'}  observed {np.round(obs_d[c][sl], 3)}  "
                      f"synthetic {np.round(syn_d[c][sl], 3)}  removable {np.round(rm_d[c][sl], 3)}")
                print(f"    {' '*(len(CAT_CN[c])+2)}  inject weights {np.round(W[c][sl], 3)}  "
                      f"thin prob {np.round(thin[c][sl], 2)}")
        print("  inject rate per m (sum of bin deficits):", np.round(inject, 3),
              " category total diff:", np.round(obs["rate"] - syn_ng["rate"], 3))

    np.savez(args.npz,
             lat=np.array([r["lat"] for r in rows], np.float32),
             dz=np.array([r["dz"] for r in rows], np.float32),
             angle=np.array([r["angle"] for r in rows], np.float32),
             len_ratio=np.array([r["len_ratio"] for r in rows], np.float32),
             length=np.array([r["length"] for r in rows], np.float32),
             len_bin=np.array([r["len_bin"] for r in rows], np.int8),
             cat=np.array([r["cat"] for r in rows], np.int8),
             depth=np.array([r["depth"] for r in rows], np.float32),
             parent_len=np.array([r["parent_len"] for r in rows], np.float32),
             map_name=np.array([r["map"] for r in rows]),
             len_edges=LEN_EDGES, cats=np.array(CATS),
             cat_rule=np.array(f"below: lat<{BELOW_LAT} & dz<={BELOW_DZ}; parallel: {PAR_LAT[0]}<=lat<={PAR_LAT[1]} & |dz|<{PAR_DZ}; else other"),
             rate_per_m=obs["rate"].astype(np.float32),
             share=obs["share"].astype(np.float32),
             share_long=obs["share_long"].astype(np.float32),
             synth_nonghost_rate_per_m=(syn_ng["rate"] if syn_ng is not None else np.zeros(3)).astype(np.float32),
             inject_rate_per_m=inject.astype(np.float32),
             thin_prob=thin.astype(np.float32),
             dz_bin_edges=DZ_BIN_EDGES.astype(np.float64),
             dz_bin_w=W.astype(np.float32),
             gt_len_total=np.float32(obs["gt_len"]),
             source=np.array(f"calibration surveys; {args.sw} skeleton graphs vs gt_graph"))
    print("npz ->", args.npz, "N =", len(rows))


if __name__ == "__main__":
    main()
