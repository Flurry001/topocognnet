"""Segment-level GNN refiner trained on curriculum maps, plus shared segment and centerline helpers.

Each noisy segment is a graph node. Message passing over segment adjacency predicts a grouping
embedding (segments of one pipe cluster together, discriminative loss), a consensus radius and a
centerline correction. Curriculum: level 1 one straight pipe, 2 shaped, 3 a few interleaved, 4 complex.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from topocognnet.procedural.curriculum import make_curriculum
from topocognnet.corruption.edge_corruptor import EdgeCorruptor
from topocognnet.corruption.map_apply import corrupt_map


def segments(noisy):
    segs = []
    for e in noisy["edges"]:
        pl = np.asarray(e["polyline"], float)
        if len(pl) < 2:
            continue
        a, b, mid = pl[0], pl[-1], pl.mean(0)
        t = b - a; L = float(np.linalg.norm(t)); t = t / (L + 1e-9)
        r = float(np.mean(e.get("radius_profile") or [0.02]))
        segs.append(dict(a=a, b=b, mid=mid, t=t, L=L, r=r, pts=pl,
                         material=e.get("material", "UNK"),
                         ghost=bool(e.get("ghost"))))                 # ghost flag set by the Corruption Injector
    return segs


def adjacency(segs, thr=0.06):
    n = len(segs); A = np.eye(n, dtype=np.float32)
    ends = [(s["a"], i) for i, s in enumerate(segs)] + [(s["b"], i) for i, s in enumerate(segs)]
    for x in range(len(ends)):
        for y in range(x + 1, len(ends)):
            i, j = ends[x][1], ends[y][1]
            if i != j and np.linalg.norm(ends[x][0] - ends[y][0]) < thr:
                A[i, j] = A[j, i] = 1.0
    return A / A.sum(1, keepdims=True)          # row-normalized mean aggregation


def feats(segs):
    # normalized so radius (~0.03m) isn't swamped by map coords (~4m)
    return np.array([[*(s["mid"] / 4.0), *s["t"], s["L"] / 4.0, s["r"] * 20.0]
                     for s in segs], np.float32)  # [N,8]


def _proj_polyline(p, cp):
    """Perpendicular foot of p on the clean polyline cp -> (distance, point)."""
    a, b = cp[:-1], cp[1:]; ab = b - a
    L2 = (ab * ab).sum(1) + 1e-12
    t = np.clip(((p - a) * ab).sum(1) / L2, 0.0, 1.0)
    q = a + t[:, None] * ab
    d = np.linalg.norm(p - q, axis=1); k = int(np.argmin(d))
    return d[k], q[k]


def targets(segs, clean):
    cpoly = [np.asarray(e.polyline, float) for e in clean.edges]
    crad = [float(np.mean(e.radius_profile)) for e in clean.edges]
    pid, rt, cnear = [], [], []
    for s in segs:
        dmin, near = [], []
        for cp in cpoly:
            d, q = _proj_polyline(s["mid"], cp); dmin.append(d); near.append(q)
        j = int(np.argmin(dmin))
        pid.append(j if dmin[j] < 0.15 else -1)  # -1 = spurious (no real pipe)
        rt.append(crad[j]); cnear.append(near[j])
    return np.array(pid), np.array(rt, np.float32), np.array(cnear, np.float32)


class SegGNN(nn.Module):
    def __init__(self, in_dim=8, hid=64, emb=8, layers=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, hid), nn.SiLU(), nn.Linear(hid, hid))
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(2 * hid, hid), nn.SiLU(), nn.Linear(hid, hid))
                                  for _ in range(layers)])
        self.emb = nn.Linear(hid, emb)
        self.rad = nn.Linear(hid, 1)
        # geometry head sees hidden + explicit wobble signal (pos - neighbor-mean pos)
        self.dmid = nn.Sequential(nn.Linear(hid + 3, hid), nn.SiLU(), nn.Linear(hid, 3))

    def forward(self, x, A):
        h = self.enc(x)
        for m in self.msg:
            h = h + m(torch.cat([h, A @ h], -1))
        pos = x[:, :3] * 4.0                         # meters
        dev = pos - A @ pos                          # high-freq cross-track wobble off the local line
        dm = self.dmid(torch.cat([h, dev * 20.0], -1))
        return (F.normalize(self.emb(h), dim=-1),
                F.softplus(self.rad(h)).squeeze(-1), dm)


def disc_loss(emb, pid, dv=0.1, dd=0.5):
    ids = [c for c in set(pid.tolist()) if c >= 0]
    if not ids:
        return emb.sum() * 0.0
    var, means = 0.0, []
    for c in ids:
        m = emb[pid == c]; mu = m.mean(0); means.append(mu)
        var = var + F.relu(torch.norm(m - mu, dim=-1) - dv).pow(2).mean()
    var = var / len(ids)
    push = emb.sum() * 0.0
    if len(ids) > 1:
        M = torch.stack(means); k = 0
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                push = push + F.relu(2 * dd - torch.norm(M[i] - M[j])).pow(2); k += 1
        push = push / k
    return var + push


def cluster(emb, bw=0.7):
    """Greedy embedding clustering -> (segment group ids, number of groups)."""
    e = emb.detach().cpu().numpy(); n = len(e); lab = -np.ones(n, int); c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        lab[(e @ e[i]) > bw] = c; c += 1        # cosine sim > bw -> same pipe
    return lab, c


def gen_pool(n, level, seed0, corr, r_outlier=0.0, w_outlier=0.0):
    """Build a training pool; r_outlier / w_outlier perturb input radius / midpoints while targets stay clean."""
    pool = []
    for k in range(n):
        g = make_curriculum(seed0 + k, level)
        corr.rng = np.random.default_rng(seed0 + k)
        noisy, _ = corrupt_map(g, corr)
        segs = segments(noisy)
        if len(segs) < 2:
            continue
        pid, rt, cnear = targets(segs, g)
        x = feats(segs)
        rng = np.random.default_rng(seed0 + k + 7)
        if len(segs) >= 3 and rng.random() < r_outlier:
            x[rng.integers(len(segs)), 7] *= float(rng.uniform(1.8, 2.6))
        if rng.random() < w_outlier:                            # amplify cross-track waviness
            amp = float(rng.uniform(2.0, 3.5)); keep = pid >= 0
            mid = x[:, :3] * 4.0
            newmid = np.where(keep[:, None], cnear + amp * (mid - cnear), mid)
            x[:, :3] = newmid / 4.0
        pool.append((x, adjacency(segs), pid, rt, cnear, len(g.edges)))
    return pool


def evaluate(model, pool, device):
    n_ok = 0; rad_err = []; ncl_err = []; wav_before = []; wav_after = []
    for x, A, pid, rt, cnear, npipe in pool:
        e, r, dm = model(torch.tensor(x, device=device), torch.tensor(A, device=device))
        lab, nc = cluster(e)
        ncl_err.append(abs(nc - npipe))
        keep = pid >= 0
        rad_err += (np.abs(r.detach().cpu().numpy()[keep] / 20.0 - rt[keep])).tolist()
        mid = x[:, :3] * 4.0                                  # meters
        corr_mid = mid + dm.detach().cpu().numpy() / 20.0
        wav_before += np.linalg.norm(mid[keep] - cnear[keep], axis=1).tolist()
        wav_after += np.linalg.norm(corr_mid[keep] - cnear[keep], axis=1).tolist()
        n_ok += int(nc == npipe)
    return (n_ok / len(pool), float(np.mean(ncl_err)), float(np.mean(rad_err)) * 1000,
            float(np.mean(wav_before)) * 1000, float(np.mean(wav_after)) * 1000)


def _line_fit(P, w=None):
    """Optionally weighted PCA line through P -> (centroid, unit direction)."""
    if w is None:
        c = P.mean(0)
        return c, np.linalg.svd(P - c)[2][0]
    w = np.asarray(w, float); w = w / (w.sum() + 1e-9)
    c = (w[:, None] * P).sum(0)
    cov = (P - c).T @ ((w[:, None]) * (P - c))
    return c, np.linalg.svd(cov)[0][:, 0]


def _perp(pt, c, u):
    return float(np.linalg.norm((pt - c) - np.dot(pt - c, u) * u))


def _proj(pt, c, u):
    return c + np.dot(pt - c, u) * u


def _calibrate_sigma(P, sigma0=0.004, k=2.0):
    """Estimate cross-track noise sigma as the median line-fit RMS over the pipe's straight runs."""
    sigma = sigma0
    for _ in range(2):
        bp = _segment_rms(P, sigma, k)
        rms = []
        for r in range(len(bp) - 1):
            Q = P[bp[r]:bp[r + 1] + 1]
            if len(Q) >= 6:
                c, u = _line_fit(Q)
                rms.append(np.sqrt(np.mean([_perp(q, c, u) ** 2 for q in Q])))
        if rms:
            sigma = float(np.clip(np.median(rms), 0.0015, 0.02))
    return sigma


def _order_chain(P):
    """Order points by greedy nearest-neighbour hops from the point farthest from the centroid."""
    n = len(P); used = np.zeros(n, bool)
    cur = int(np.argmax(np.linalg.norm(P - P.mean(0), axis=1)))
    order = [cur]; used[cur] = True
    for _ in range(n - 1):
        d = np.linalg.norm(P - P[cur], axis=1); d[used] = np.inf
        cur = int(np.argmin(d)); order.append(cur); used[cur] = True
    return np.array(order)


def _order_mst(P):
    """Order dense points along the longest path of their kNN minimum spanning tree.

    MST edges are local, so the order never jumps across a sharp corner and outlier branches drop off.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path, connected_components
    from scipy.spatial import cKDTree
    n = len(P)
    if n < 3:
        return np.arange(n)
    k = min(8, n - 1)
    dist, idx = cKDTree(P).query(P, k + 1)
    G = sp.coo_matrix((dist[:, 1:].ravel(), (np.repeat(np.arange(n), k), idx[:, 1:].ravel())),
                      shape=(n, n)).tocsr()
    M = minimum_spanning_tree(G.maximum(G.T))
    M = (M + M.T)
    ncomp, lab = connected_components(M, directed=False)
    if ncomp > 1:                                        # bridge components by nearest points
        M = M.tolil()
        base = np.where(lab == 0)[0]
        for c in range(1, ncomp):
            b = np.where(lab == c)[0]
            dd, ii = cKDTree(P[base]).query(P[b]); j = int(np.argmin(dd))
            M[base[ii[j]], b[j]] = M[b[j], base[ii[j]]] = dd[j]
        M = M.tocsr()
    d0 = shortest_path(M, indices=0); u = int(np.nanargmax(np.where(np.isfinite(d0), d0, -1)))
    du, pred = shortest_path(M, indices=u, return_predecessors=True)
    v = int(np.nanargmax(np.where(np.isfinite(du), du, -1)))
    path, cur = [], v                                    # tree diameter path u -> v
    while cur != u and cur >= 0:
        path.append(cur); cur = int(pred[cur])
    path.append(u)
    return np.array(path[::-1])


def _ordered_dense(sub, thr=0.08):
    """Chain segments through shared endpoints and return their points in walk order."""
    n = len(sub)
    ends = [(np.asarray(s["a"], float), np.asarray(s["b"], float)) for s in sub]

    def near(pt, exclude):
        return [(j, e) for j in range(n) if j != exclude
                for e in (0, 1) if np.linalg.norm(ends[j][e] - pt) < thr]

    start, start_end = 0, 0                                  # begin at a free end
    for i in range(n):
        for e in (0, 1):
            if not near(ends[i][e], i):
                start, start_end = i, e; break
        else:
            continue
        break
    order, used, cur, cin = [], [False] * n, start, start_end
    while not used[cur]:
        used[cur] = True
        pts = np.asarray(sub[cur]["pts"], float)
        order.append(pts[::-1] if cin == 1 else pts)        # entry end first
        nxt = next((je for je in near(ends[cur][1 - cin], cur) if not used[je[0]]), None)
        if nxt is None:
            break
        cur, cin = nxt
    for i in range(n):
        if not used[i]:
            order.append(np.asarray(sub[i]["pts"], float))
    return np.vstack(order)


def _segment_rms(P, sigma, k=2.0):
    """Split ordered points into straight runs; a run stays whole while its line-fit RMS is within k*sigma.

    Using the run RMS rather than the max deviation means a single noise spike cannot create a corner.
    """
    tol = k * sigma + 1e-4
    splits = []

    def rec(i, j):
        if j - i < 2:
            return
        c, u = _line_fit(P[i:j + 1])
        d = np.array([_perp(P[m], c, u) for m in range(i, j + 1)])
        if np.sqrt(np.mean(d ** 2)) <= tol:
            return
        m = i + int(np.argmax(d))
        if m in (i, j):
            m = (i + j) // 2
        rec(i, m); splits.append(m); rec(m, j)

    rec(0, len(P) - 1)
    return np.array(sorted({0, len(P) - 1, *splits}))


def _find_corners(P, sigma, w=0.3, min_gap=0.2):
    """Find sharp corners: points where two lines over a +-w arc window fit much better than one.

    A corner needs an RMS gain above 2 sigma and a turn above 20 degrees, so gentle curves are not
    flagged. Corners closer than min_gap (m) are suppressed.
    """
    n = len(P)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    score = np.zeros(n)
    for i in range(2, n - 2):
        Lm = (s >= s[i] - w) & (s < s[i]); Rm = (s > s[i]) & (s <= s[i] + w)
        if Lm.sum() < 3 or Rm.sum() < 3:
            continue
        cl, ul = _line_fit(P[Lm]); cr, ur = _line_fit(P[Rm])
        ang = np.degrees(np.arccos(abs(np.clip(ul @ ur, -1, 1))))
        both = Lm | Rm; both[i] = True
        c1, u1 = _line_fit(P[both])
        r1 = np.sqrt(np.mean([_perp(p, c1, u1) ** 2 for p in P[both]]))
        two = [_perp(p, cl, ul) for p in P[Lm]] + [_perp(p, cr, ur) for p in P[Rm]]
        r2 = np.sqrt(np.mean(np.square(two)))
        if r1 - r2 > 2 * sigma and ang > 20:
            score[i] = r1 - r2
    corners = []                                                     # non-max suppression by arc length
    for i in np.argsort(-score):
        if score[i] <= 0:
            break
        if all(abs(s[i] - s[c]) >= min_gap for c in corners):
            corners.append(i)
    return sorted(corners)


def _fit_run(P, sigma, npoints):
    from scipy.interpolate import splprep, splev
    if len(P) < 4:
        return P
    try:
        tck, _ = splprep(P.T, s=len(P) * sigma ** 2, k=3)            # residual RMS ~= sigma
        out = np.stack(splev(np.linspace(0, 1, npoints), tck), axis=1)
        return np.clip(out, P.min(0) - 0.05, P.max(0) + 0.05)
    except Exception:
        return P


def _is_outlier(P, i, sigma, w=3):
    """True if the point's neighbours are collinear and the point is off their line (corners are kept)."""
    lo, hi = max(0, i - w), min(len(P), i + w + 1)
    idx = [j for j in range(lo, hi) if j != i]
    if len(idx) < 3:
        return False
    c, u = _line_fit(P[idx])
    nbr = np.sqrt(np.mean([_perp(P[j], c, u) ** 2 for j in idx]))
    return nbr < 2.0 * sigma and _perp(P[i], c, u) > 4.0 * sigma


def _smooth_centerline(pts, reorder=True):
    """Corner-preserving centerline denoising: split at sharp corners, fit a noise-matched spline per run."""
    if len(pts) < 4:
        return pts
    P = pts[_order_chain(pts)] if reorder else np.asarray(pts, float)
    sigma = _calibrate_sigma(P)
    keep = np.array([not _is_outlier(P, i, sigma) for i in range(len(P))])
    P = P[keep]
    P = P[np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > 5e-4])]
    if len(P) < 4:
        return P
    bp = [0, *(_find_corners(P, sigma)), len(P) - 1]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    out = []
    for r in range(len(bp) - 1):
        run = P[bp[r]:bp[r + 1] + 1]
        npts = max(4, int((s[bp[r + 1]] - s[bp[r]]) / 0.04))         # ~4cm resolution
        seg = _fit_run(run, sigma, npts)
        out.append(seg if r == 0 else seg[1:])
    return np.vstack(out)


def refine_graph(model, noisy, device):
    """Cluster segments into pipes; each becomes one edge with a smoothed centerline and median radius."""
    segs = segments(noisy)
    if not segs:
        return {"nodes": [], "edges": []}
    x = feats(segs); A = adjacency(segs)
    with torch.no_grad():
        e, r, dm = model(torch.tensor(x, device=device), torch.tensor(A, device=device))
    lab, nc = cluster(e)
    rad = r.detach().cpu().numpy() / 20.0
    nodes, edges, nid, eid = [], [], 0, 0
    for c in range(nc):
        idx = np.where(lab == c)[0]
        if len(idx) == 0:
            continue
        rc = float(np.median(rad[idx]))
        if len(idx) == 1:
            s = segs[idx[0]]; poly = np.stack([s["a"], s["b"]])
        else:
            dense = np.vstack([segs[i]["pts"] for i in idx])
            poly = _smooth_centerline(dense[_order_mst(dense)], reorder=False)
        nodes += [{"id": nid, "pos": poly[0].tolist(), "node_kind": "endpoint"},
                  {"id": nid + 1, "pos": poly[-1].tolist(), "node_kind": "endpoint"}]
        edges.append({"id": eid, "u": nid, "v": nid + 1, "polyline": poly.tolist(),
                      "radius_profile": [rc] * len(poly)})
        nid += 2; eid += 1
    return {"nodes": nodes, "edges": edges}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--ckpt", default="checkpoints/corruption_injector/edge_diffusion.pt")
    ap.add_argument("--out", default="runs/seggnn_l1.pt")
    ap.add_argument("--cache", default=None, help="load a precomputed pool (gen_cache.py) instead of generating")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.cache:
        import pickle
        with open(args.cache, "rb") as f:
            d = pickle.load(f)
        train, val = d["train"], d["val"]; val_ro = val_wo = val
        print(f"loaded cache: train={len(train)} val={len(val)}")
    else:
        corr = EdgeCorruptor(args.ckpt, seed=0)
        print("generating pool...")
        train = gen_pool(args.n_train, args.level, 10000, corr, r_outlier=0.4, w_outlier=0.4)
        val = gen_pool(args.n_val, args.level, 900000, corr)
        val_ro = gen_pool(args.n_val, args.level, 800000, corr, r_outlier=1.0)
        val_wo = gen_pool(args.n_val, args.level, 700000, corr, w_outlier=1.0)
        print(f"train={len(train)} val={len(val)} val_ro={len(val_ro)} val_wo={len(val_wo)}")

    model = SegGNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    import os; os.makedirs("runs", exist_ok=True)
    best = 1e9
    for ep in range(args.epochs):
        model.train(); tot = 0.0
        for x, A, pid, rt, cnear, _ in train:
            xt = torch.tensor(x, device=device); At = torch.tensor(A, device=device)
            e, r, dm = model(xt, At)
            loss = disc_loss(e, torch.tensor(pid, device=device))
            keep = torch.tensor(pid >= 0, device=device)
            if keep.any():
                loss = loss + F.mse_loss(r[keep], (torch.tensor(rt, device=device) * 20.0)[keep])
                mid = xt[:, :3] * 4.0
                dtgt = (torch.tensor(cnear, device=device) - mid) * 20.0
                loss = loss + F.mse_loss(dm[keep], dtgt[keep])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += float(loss)
        sched.step()
        if ep % 5 == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                acc, ncl, rad, _, _ = evaluate(model, val, device)
                _, _, rad_o, _, _ = evaluate(model, val_ro, device)
                _, _, _, wb, wa = evaluate(model, val_wo, device)
            score = rad + rad_o + wa + 100 * (1 - acc)     # grouping + radius + waviness
            tag = ""
            if score < best:
                best = score; torch.save(model.state_dict(), args.out); tag = "  *saved"
            print(f"[ep {ep:3d}] loss={tot/len(train):.4f}  pipe_count_acc={acc:.3f}  "
                  f"radius_MAE={rad:.1f} outlier_radius={rad_o:.1f}mm  outlier_wobble {wb:.1f}->{wa:.1f}mm{tag}")
    print(f"best saved to {args.out}")


if __name__ == "__main__":
    main()
