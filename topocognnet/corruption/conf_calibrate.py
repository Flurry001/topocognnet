"""Build the per-edge confidence library used by the Corruption Injector from predicted surveys.

Each predicted edge on maps held out from Patch Reconstructor training gives (confidence, p_low,
gt_frac, d_mean, label); the per-depth false-edge rate is also compared with a synthetic pool.

usage: python -m topocognnet.corruption.conf_calibrate [--pool POOL.pkl] [--n-items 300]
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .conf_lib import (DEPTH_EDGES, LEN_EDGES, LABELS, MIN_BUCKET, MATCH_TOL,
                       densify, edge_geom, label_of, depth_bin, len_bin)

# calibration maps, held out from Patch Reconstructor training
CALIB_MAPS = [f"map_env1_{i:03d}" for i in range(12, 20)] + [f"map_env2_{i:03d}" for i in range(45, 60)]
import os as _os
if _os.environ.get("CALIB_MAPS"):          # file with one map name per line
    CALIB_MAPS = [l.strip() for l in open(_os.environ["CALIB_MAPS"]) if l.strip()]
    print(f"[calib] CALIB_MAPS override: {len(CALIB_MAPS)} maps")
# skeleton graphs (edges need radius_profile) and fused occupancy fields can live in separate dirs
SW = Path("runs/sw/reconstructor/train/attr")
OCC = Path("runs/sw/reconstructor/train/occ")
MAPS = Path("data/maps")
OUT_DIR = Path(__file__).resolve().parent


def edge_rows(edges, gt_tree, occ=None, map_name=""):
    """Per-edge attribute rows; confidence and p_low are read from occ when it is given."""
    rows = []
    for e in edges:
        pl = np.asarray(e["polyline"], float)
        if len(pl) < 2:
            continue
        L, z, d = edge_geom(pl)
        if len(d) == 0:
            continue
        dist = gt_tree.query(d)[0] if gt_tree is not None else np.full(len(d), 9.0)
        gt_frac = float(np.mean(dist <= MATCH_TOL))
        row = {"map": map_name, "edge_id": int(e.get("id", -1)), "n_pts": len(d),
               "length": L, "depth": z, "gt_frac": gt_frac, "d_mean": float(dist.mean()),
               "label": label_of(gt_frac), "depth_bin": depth_bin(z), "len_bin": len_bin(L),
               "spurious": bool(e.get("spurious", False)), "ghost": bool(e.get("ghost", False)),
               "spurious_long": bool(e.get("spurious_long", False))}
        rp = np.asarray(e.get("radius_profile") or [], float)
        row["radius"] = float(rp.mean()) if len(rp) else np.nan
        row["radius_vstd"] = float(rp.std()) if len(rp) else np.nan
        if occ is not None:
            idx = np.clip(np.floor(d / 0.005).astype(int), 0, [47, 799, 799])  # 5 mm voxels
            P = occ[idx[:, 0], idx[:, 1], idx[:, 2]].astype(float)
            row["confidence"] = float(P.mean()); row["p_low"] = float(np.percentile(P, 10))
        else:
            row["confidence"] = float(e.get("confidence", np.nan))
            row["p_low"] = float(e.get("p_low", np.nan))
        rows.append(row)
    return rows


def build_calib_rows(sw=SW, occ_dir=OCC, occ_suffix="_topofield_swocc.npz"):
    rows = []
    for M in CALIB_MAPS:
        sk = Path(sw) / f"{M}_skelgraph.json"
        oc = Path(occ_dir) / f"{M}{occ_suffix}"
        gtf = MAPS / M / "gt_graph.json"
        if not (sk.exists() and oc.exists() and gtf.exists()):
            print("missing files, skipping", M); continue
        g = json.loads(sk.read_text()); gt = json.loads(gtf.read_text())
        occ = np.load(oc)["occ"]
        gt_pts = np.concatenate([densify(e["polyline"]) for e in gt["edges"]
                                 if len(e.get("polyline") or []) >= 2])
        tree = cKDTree(gt_pts)
        r = edge_rows(g["edges"], tree, occ=occ, map_name=M)
        rows += r
        nf = sum(1 for x in r if x["label"] == "false")
        print(f"{M}: {len(r)} edges, false {nf}", flush=True)
    return rows


def q(v, ps=(25, 50, 75)):
    v = np.asarray(v, float)
    return tuple(float(np.percentile(v, p)) for p in ps) if len(v) else (np.nan,) * len(ps)


def report_rows(rows, title, with_conf=True):
    print(f"\n==== {title}: {len(rows)} edges ====")
    labs = np.array([r["label"] for r in rows]); conf = np.array([r["confidence"] for r in rows])
    L = np.array([r["length"] for r in rows]); db = np.array([r["depth_bin"] for r in rows])
    for lab in LABELS:
        m = labs == lab
        line = f"  {lab:8s} n={m.sum():5d} ({m.mean():5.1%})"
        if with_conf and m.any():
            c25, c50, c75 = q(conf[m]); pl = q([r["p_low"] for r, mm in zip(rows, m) if mm])
            line += f"  conf q25/50/75={c25:.3f}/{c50:.3f}/{c75:.3f}  p_low q50={pl[1]:.3f}"
        line += f"  len q25/50/75={q(L[m])[0]*100:.0f}/{q(L[m])[1]*100:.0f}/{q(L[m])[2]*100:.0f}cm"
        print(line)
    if with_conf:
        hi = conf >= 0.9
        print(f"  c>=0.9: n={hi.sum()} false rate={np.mean(labs[hi]=='false'):.3f} (partial {np.mean(labs[hi]=='partial'):.3f})")
        print(f"  c< 0.9: n={(~hi).sum()} false rate={np.mean(labs[~hi]=='false'):.3f} (partial {np.mean(labs[~hi]=='partial'):.3f})")
        for t in (0.5, 0.7, 0.8, 0.95):
            h = conf >= t
            print(f"    c>={t}: n={h.sum()} false rate={np.mean(labs[h]=='false') if h.any() else np.nan:.3f}")
    print("  false rate per depth bin (by count / by length):")
    fr, fl = [], []
    for b in range(len(DEPTH_EDGES) - 1):
        m = db == b
        f = labs[m] == "false"
        rate = float(f.mean()) if m.any() else np.nan
        lshare = float(L[m][f].sum() / max(L[m].sum(), 1e-9)) if m.any() else np.nan
        fr.append(rate); fl.append(lshare)
        print(f"    {DEPTH_EDGES[b]*100:4.0f}-{DEPTH_EDGES[b+1]*100:4.0f}cm: n={m.sum():5d} false rate={rate:.3f} length share={lshare:.3f} "
              f"false len q50={q(L[m][f])[1]*100 if f.any() else np.nan:.1f}cm")
    m = labs == "false"
    print(f"  false len q25/50/75={q(L[m])[0]*100:.1f}/{q(L[m])[1]*100:.1f}/{q(L[m])[2]*100:.1f}cm, "
          f">10cm among false {np.mean(L[m]>0.10) if m.any() else np.nan:.2f}, false share {m.mean():.3f}")
    return np.array(fr), np.array(fl)


def bucket_table(rows):
    print("\n  bucket counts (label x depth bin x length bin), * = below min_bucket, falls back:")
    for lab in LABELS:
        for b in range(len(DEPTH_EDGES) - 1):
            cnts = []
            for lb in range(len(LEN_EDGES) - 1):
                n = sum(1 for r in rows if r["label"] == lab and r["depth_bin"] == b and r["len_bin"] == lb)
                cnts.append(f"{n:4d}{'*' if n < MIN_BUCKET else ' '}")
            print(f"    {lab:8s} z{b}: " + " ".join(cnts))


def synth_rows(pool, n_items):
    d = pickle.load(open(pool, "rb"))
    rows = []
    for it in d["train"][:n_items]:
        gt_pts = np.concatenate([densify(pl) for pl, _ in it["clean"] if len(pl) >= 2])
        tree = cKDTree(gt_pts)
        rows += edge_rows(it["noisy"]["edges"], tree, occ=None, map_name=it["noisy"].get("graph_id", ""))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", default="runs/refiner/reconstructor/pool_synth.pkl")
    ap.add_argument("--n-items", type=int, default=300)
    ap.add_argument("--csv", default="runs/corruption/conf_lib.csv")
    ap.add_argument("--npz", default="runs/corruption/conf_lib.npz")
    ap.add_argument("--sw", default=str(SW), help="skeleton graph dir (edges need radius_profile)")
    ap.add_argument("--occ-suffix", default="_topofield_swocc.npz",
                    help="occupancy file suffix; occupancy-only models use _<name>_swocc.npz")
    ap.add_argument("--occ", default=str(OCC), help="directory of topofield_swocc.npz files")
    ap.add_argument("--skip-pool", action="store_true")
    args = ap.parse_args()

    print(f"[conf_calibrate] sw={args.sw} occ={args.occ} -> {args.npz}", flush=True)
    rows = build_calib_rows(args.sw, args.occ, getattr(args, "occ_suffix", "_topofield_swocc.npz"))
    keys = ["map", "edge_id", "n_pts", "length", "depth", "gt_frac", "d_mean", "label",
            "depth_bin", "len_bin", "confidence", "p_low"]
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print("csv ->", args.csv)
    fr_obs, fl_obs = report_rows(rows, "predicted surveys")
    bucket_table(rows)

    # among true edges, confidence should fall as d_mean grows (basis for d_cond sampling)
    from scipy.stats import spearmanr
    tr = [r for r in rows if r["label"] == "true"]
    rho = spearmanr([r["d_mean"] for r in tr], [r["confidence"] for r in tr]).correlation
    print(f"\n  true edges d_mean~confidence Spearman={rho:.3f} (n={len(tr)})")
    dm = np.array([r["d_mean"] for r in tr]); cf = np.array([r["confidence"] for r in tr])
    for lo, hi in ((0, 0.005), (0.005, 0.01), (0.01, 0.015), (0.015, 0.02), (0.02, 0.03)):
        m = (dm >= lo) & (dm < hi)
        if m.any():
            print(f"    d_mean {lo*100:.1f}-{hi*100:.1f}cm: n={m.sum()} conf q25/50/75={q(cf[m])[0]:.3f}/{q(cf[m])[1]:.3f}/{q(cf[m])[2]:.3f}")

    fdw = np.ones(len(DEPTH_EDGES) - 1)
    fr_syn = None
    if not args.skip_pool and Path(args.pool).exists():
        srows = synth_rows(args.pool, args.n_items)
        fr_syn, fl_syn = report_rows(srows, f"synthetic {Path(args.pool).name} first {args.n_items} items", with_conf=False)
        labs = np.array([r["label"] for r in srows])
        for flag in ("spurious", "ghost", "spurious_long"):
            m = np.array([r[flag] for r in srows])
            if m.any():
                print(f"  flag {flag}: n={m.sum()} label mix true/partial/false = "
                      f"{np.mean(labs[m]=='true'):.2f}/{np.mean(labs[m]=='partial'):.2f}/{np.mean(labs[m]=='false'):.2f}")
        nf = ~np.array([r["spurious"] or r["ghost"] for r in srows])
        print(f"  non-injected fragments: n={nf.sum()} label true/partial/false = "
              f"{np.mean(labs[nf]=='true'):.3f}/{np.mean(labs[nf]=='partial'):.3f}/{np.mean(labs[nf]=='false'):.3f}")
        # Depth reweighting by odds: to reach the observed false rate r_b in depth bin b with the
        # synthetic true count T_b fixed, the false count must be r_b / (1 - r_b) * T_b. Weights are
        # normalized so the total false count is unchanged; only its depth distribution moves.
        db_syn = np.array([r["depth_bin"] for r in srows]); fs = labs == "false"
        F = np.array([((db_syn == b) & fs).sum() for b in range(len(fdw))], float)
        T = np.array([((db_syn == b) & ~fs).sum() for b in range(len(fdw))], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            Ft = np.where(fr_obs < 1, fr_obs / (1 - fr_obs), 1.0) * T
            w = np.where(F > 0, Ft / F, 1.0)
        w = np.nan_to_num(w, nan=1.0, posinf=1.0)
        if F.sum() > 0 and np.dot(w, F) > 0:
            fdw = w * F.sum() / np.dot(w, F)
        print("\n  false rate per depth bin observed/synthetic:", np.round(fr_obs, 3), np.round(fr_syn, 3))
        print("  false_depth_weight (odds method, total synthetic false count kept):", np.round(fdw, 3))

    lab_id = np.array([LABELS.index(r["label"]) for r in rows])
    np.savez(args.npz,
             conf=np.array([r["confidence"] for r in rows], np.float32),
             p_low=np.array([r["p_low"] for r in rows], np.float32),
             d_mean=np.array([r["d_mean"] for r in rows], np.float32),
             depth=np.array([r["depth"] for r in rows], np.float32),
             length=np.array([r["length"] for r in rows], np.float32),
             gt_frac=np.array([r["gt_frac"] for r in rows], np.float32),
             label_id=lab_id,
             depth_bin=np.array([r["depth_bin"] for r in rows], np.int8),
             len_bin=np.array([r["len_bin"] for r in rows], np.int8),
             map_name=np.array([r["map"] for r in rows]),
             depth_edges=DEPTH_EDGES, len_edges=LEN_EDGES, min_bucket=MIN_BUCKET,
             labels=np.array(LABELS),
             fallback_rule=np.array("bucket=label x depth x len; <min_bucket -> (1) label x depth (2) label x depth+-1 "
                                    "(3) label (4) whole library"),
             false_rate_by_depth=fr_obs.astype(np.float32),
             false_len_share_by_depth=fl_obs.astype(np.float32),
             false_rate_by_depth_synth=(fr_syn if fr_syn is not None else np.full(4, np.nan)).astype(np.float32),
             false_depth_weight=fdw.astype(np.float32),
             false_radius=np.array([r["radius"] for r in rows if r["label"] == "false"
                                    and np.isfinite(r["radius"])], float),
             false_radius_vstd=np.array([r["radius_vstd"] for r in rows if r["label"] == "false"
                                         and np.isfinite(r["radius"])], float),
             source=np.array(f"calibration surveys; sw={args.sw} occ={args.occ}"))
    print("npz ->", args.npz, "N =", len(rows),
          "false_radius N =", sum(1 for r in rows if r["label"] == "false" and np.isfinite(r["radius"])))


if __name__ == "__main__":
    main()
