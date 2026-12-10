"""Train the Graph Refiner linking stage (the Linker) on pairs of corrupted and clean graphs.

Candidates, geometric features and labels come from the noisy graph; a frozen Completer (BEV U-Net)
gives decoder features sampled at 8 points along each candidate; the Linker is trained with a softmax
cross-entropy over the candidates of each endpoint. Augmentation: whole-map flips and transpose, and
dropping all confidence attributes with probability --attr-drop. The best checkpoint maximizes the F
score of link precision and gap recall on the validation set.

  python -m topocognnet.refiner.train_linkd \\
      --pools <pool.pkl> --bev-ckpt checkpoints/graph_refiner/completer.pt \\
      --epochs 20 --out <linker.pt>
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import linkd as L
from .bev import rasterize_bev_input

DEFAULT_BEV = "runs/refiner/reconstructor/completer.pt"
FALLBACK_BEV = "checkpoints/graph_refiner/completer.pt"


class LinkDS(Dataset):
    """item -> candidate tensors, labels and fp16 BEV raster; augmented for training, deterministic for val."""

    def __init__(self, items, train=True, aug=True, attr_drop=0.1, seed=0):
        self.items = items
        self.train = train
        self.aug = aug and train
        self.attr_drop = attr_drop if train else 0.0
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        G, clean = it["noisy"], it["clean"]
        rng = np.random.default_rng((torch.initial_seed() + self.seed + 7919 * i) % (2 ** 32)) \
            if self.train else np.random.default_rng(i)
        attr_mode = "auto"
        if self.aug:
            fy, fx, tr = (rng.random(3) < 0.5).tolist()
            G, clean = L.transform_graph(G, clean, fy, fx, tr)
        if self.attr_drop > 0 and rng.random() < self.attr_drop:
            attr_mode = "none"
        T = L.build_item_tensors(G, attr_mode)
        y, gaps, assign, lab = L.make_labels(T, clean)
        x = rasterize_bev_input(G).astype(np.float16)
        return dict(x=x, geo=T["geo"], ctx=T["ctx"], pts=T["pts"], mask=T["mask"],
                    types=T["types"], y=y, gaps=[g for g in gaps if not L.gap_deferred(g)],
                    n_deferred=sum(1 for g in gaps if L.gap_deferred(g)), lab=lab,
                    dec=dict(ends=T["ends"], cands=T["cands"]),
                    mode=it.get("mode", "synth"), attr_mode=attr_mode)


def _collate(b):
    return b


def load_pools(paths, limit=0):
    train, val = [], []
    for p in paths:
        P = pickle.load(open(p, "rb"))
        train += P["train"]; val += P["val"]
        print(f"[pool] {p}: train {len(P['train'])} val {len(P['val'])}", flush=True)
    if limit:
        train, val = train[:limit], val[:max(4, limit // 10)]
    return train, val


def forward_batch(model, bev, batch, device):
    """list of items -> (logits, y, mask, types, per-item slices); items without endpoints are skipped."""
    keep = [b for b in batch if len(b["mask"])]
    if not keep:
        return None
    Fm, P = bev.run_batch([b["x"] for b in keep])
    bf, geo, ctx, pts_all, mask, types, y = [], [], [], [], [], [], []
    slices = []
    off = 0
    for i, b in enumerate(keep):
        n = len(b["mask"])
        pts = torch.from_numpy(b["pts"]).reshape(n * (L.K + 1), L.NS, 3)
        bf.append(bev.sample(Fm[i:i + 1], P[i:i + 1], pts).reshape(n, L.K + 1, L.NS, bev.f_dim))
        geo.append(torch.from_numpy(b["geo"])); ctx.append(torch.from_numpy(b["ctx"]))
        mask.append(torch.from_numpy(b["mask"])); types.append(torch.from_numpy(b["types"]))
        y.append(torch.from_numpy(b["y"]))
        slices.append((b, off, off + n)); off += n
    geo = torch.cat(geo).to(device); ctx = torch.cat(ctx).to(device)
    mask = torch.cat(mask).to(device); types = torch.cat(types).to(device)
    y = torch.cat(y).to(device); bf = torch.cat(bf).to(device)
    logits = model(geo, ctx, bf, types, mask)
    return logits, y, mask, types, slices


@torch.no_grad()
def evaluate(model, bev, dl, device, thr=0.5, method="greedy"):
    model.eval()
    tot_loss = 0.0; n_b = 0
    tp = fp = fn = 0
    none_ok = none_n = 0
    n_links = n_correct = 0
    n_gaps = n_closed = n_def = 0
    n_items = 0
    by_mode = {}
    for batch in dl:
        out = forward_batch(model, bev, batch, device)
        n_items += len(batch)
        for b in batch:
            n_gaps_b = len(b["gaps"]); n_def += b["n_deferred"]
            if not len(b["mask"]):
                n_gaps += n_gaps_b
        if out is None:
            continue
        logits, y, mask, types, slices = out
        tot_loss += float(L.linkd_loss(logits, y, mask)); n_b += 1
        probs = torch.softmax(logits, -1)
        pred = (probs[:, 1:] >= thr) & mask[:, 1:]
        yy = y[:, 1:] & mask[:, 1:]
        tp += int((pred & yy).sum()); fp += int((pred & ~yy).sum()); fn += int((~pred & yy).sum())
        neg = ~yy.any(1)
        none_n += int(neg.sum()); none_ok += int((probs.argmax(1)[neg] == 0).sum())
        pr = probs.cpu().numpy()
        for b, a, z in slices:
            links = L.decode_links(b["dec"], pr[a:z], thr=thr, method=method)
            c = sum(1 for l in links if L.link_correct(l, b["lab"]))
            cl = sum(1 for g in b["gaps"] if L.gap_closed(g, links))
            n_links += len(links); n_correct += c
            n_gaps += len(b["gaps"]); n_closed += cl
            m = by_mode.setdefault(b["mode"], [0, 0, 0, 0])
            m[0] += len(links); m[1] += c; m[2] += len(b["gaps"]); m[3] += cl
    P_c = tp / max(tp + fp, 1); R_c = tp / max(tp + fn, 1)
    P_l = n_correct / max(n_links, 1); R_g = n_closed / max(n_gaps, 1)
    F = 2 * P_l * R_g / max(P_l + R_g, 1e-9)
    return dict(loss=tot_loss / max(n_b, 1), cand_P=P_c, cand_R=R_c,
                none_acc=none_ok / max(none_n, 1), link_P=P_l, gap_R=R_g, F=F,
                links=n_links, correct=n_correct, gaps=n_gaps, closed=n_closed,
                deferred=n_def, links_per_item=n_links / max(n_items, 1),
                by_mode={k: dict(link_P=v[1] / max(v[0], 1), gap_R=v[3] / max(v[2], 1),
                                 links=v[0], gaps=v[2]) for k, v in by_mode.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=["runs/refiner/reconstructor/pool.pkl"])
    ap.add_argument("--bev-ckpt", default=DEFAULT_BEV,
                    help=f"frozen Completer checkpoint for BEV features; default {DEFAULT_BEV}, falls back to {FALLBACK_BEV}")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4, help="items per step (their endpoints are concatenated)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--aug", action=argparse.BooleanOptionalAction, default=True,
                    help="whole-map flip / transpose augmentation")
    ap.add_argument("--attr-drop", type=float, default=0.1,
                    help="probability of setting all confidence/p_low to 1.0, for graphs without attributes")
    ap.add_argument("--pos-w", type=float, default=1.0, help="CE weight of endpoints with a positive candidate")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--method", default="greedy", choices=["greedy", "blossom"])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gate", default="cone", choices=["cone", "kalman"],
                    help="candidate gate: cone = fixed cone; kalman = tube gate that narrows with observed track length")
    ap.add_argument("--gate-feats", action=argparse.BooleanOptionalAction, default=False,
                    help="append Mahalanobis distance and track fit length to the features (G_DIM 34 -> 38)")
    ap.add_argument("--gate-sort", default="mah", choices=["mah", "score"],
                    help="candidate order in the kalman gate: mah = Mahalanobis distance, score = geometric score")
    ap.add_argument("--gate-near", type=float, default=None,
                    help="near-field bypass radius of the kalman gate in m (default linkd.GATE_NEAR = 0.10); "
                         "0.5 also covers right-angle corners at the cost of more candidates per endpoint")
    ap.add_argument("--gate-fit", default="adapt", choices=["adapt", "max"],
                    help="track fit window: adapt = length in 0.1..1.5 m with the smallest angle sigma; max = last 1.5 m")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gate = L.set_gate(args.gate, args.gate_feats, args.gate_sort, args.gate_fit, args.gate_near)
    print(f"[gate] {gate} G_DIM={L.G_DIM}", flush=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    bev_ckpt = args.bev_ckpt
    if not os.path.exists(bev_ckpt):
        print(f"[warn] {bev_ckpt} not found, falling back to {FALLBACK_BEV}", flush=True)
        bev_ckpt = FALLBACK_BEV
    bev = L.BevFeat(bev_ckpt, device)
    print(f"[bev] {bev_ckpt}: in_ch={bev.in_ch} out_ch={bev.out_ch} f_dim={bev.f_dim} device={device}",
          flush=True)
    model = L.LinkD(bev.f_dim, d=args.d, layers=args.layers).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[model] LinkD params={n_par / 1e6:.2f}M G_DIM={L.G_DIM} E_DIM={L.E_DIM} K={L.K} NS={L.NS}",
          flush=True)

    train, val = load_pools(args.pools, args.limit)
    ds_tr = LinkDS(train, train=True, aug=args.aug, attr_drop=args.attr_drop, seed=args.seed)
    ds_va = LinkDS(val, train=False)
    meta = dict(cfg=model.cfg, bev_ckpt=bev_ckpt, bev_in_ch=bev.in_ch, f_dim=bev.f_dim,
                const=dict(K=L.K, NS=L.NS, CAND_R=L.CAND_R, CAND_LAT=L.CAND_LAT, CAND_ANG=L.CAND_ANG,
                           T_R=L.T_R, T_LAT=L.T_LAT, T_ANG=L.T_ANG, G_DIM=L.G_DIM, E_DIM=L.E_DIM,
                           GATE=gate, K_SIG=L.K_SIG, SIG0_DEG=L.SIG0_DEG, SIG_POS_MIN=L.SIG_POS_MIN,
                           SIG_Z_MIN=L.SIG_Z_MIN, FIT_LMAX=L.FIT_LMAX, GATE_S_MAX=L.GATE_S_MAX,
                           GATE_T_MAX=L.GATE_T_MAX, GATE_NEAR=L.GATE_NEAR),
                args=vars(args))

    if args.smoke:
        t0 = time.time()
        batch = [ds_tr[i] for i in range(min(2, len(ds_tr)))]
        print(f"[smoke] built {len(batch)} items in {time.time() - t0:.1f}s: " +
              " | ".join(f"ends={len(b['mask'])} cand={int(b['mask'][:, 1:].sum())} "
                         f"pos={int(b['y'][:, 1:].sum())} gaps={len(b['gaps'])} "
                         f"x={tuple(b['x'].shape)} attr={b['attr_mode']}" for b in batch), flush=True)
        model.train()
        out = forward_batch(model, bev, batch, device)
        logits, y, mask, types, slices = out
        loss = L.linkd_loss(logits, y, mask, args.pos_w)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
        print(f"[smoke] logits={tuple(logits.shape)} loss={float(loss):.4f} grad_norm={float(gn):.3f} "
              f"finite={bool(torch.isfinite(loss))}", flush=True)
        model.zero_grad()
        dl = DataLoader(LinkDS(val[:2], train=False), batch_size=2, collate_fn=_collate)
        m = evaluate(model, bev, dl, device, args.thr, args.method)
        print(f"[smoke] untrained val: {({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != 'by_mode'})}",
              flush=True)
        return

    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                       collate_fn=_collate, persistent_workers=args.workers > 0, drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                       collate_fn=_collate, persistent_workers=args.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_ep = max(1, math.ceil(len(ds_tr) / args.batch_size))
    total = steps_ep * args.epochs; warm = steps_ep
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(total, 1)))))
    best = -1.0; step = 0
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0; nb = 0; n_nan = 0
        for batch in dl_tr:
            out = forward_batch(model, bev, batch, device)
            if out is None:
                continue
            logits, y, mask, types, slices = out
            loss = L.linkd_loss(logits, y, mask, args.pos_w)
            if not torch.isfinite(loss):
                n_nan += 1; opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            tot += float(loss); nb += 1
        tr_loss = tot / max(nb, 1)
        m = evaluate(model, bev, dl_va, device, args.thr, args.method)
        bm = " ".join(f"{k}:P{v['link_P']:.3f}/R{v['gap_R']:.3f}" for k, v in m["by_mode"].items())
        print(f"[ep {ep:3d}] train={tr_loss:.4f} nan={n_nan} | val loss={m['loss']:.4f} "
              f"cand P/R={m['cand_P']:.3f}/{m['cand_R']:.3f} none_acc={m['none_acc']:.3f} | "
              f"link_P={m['link_P']:.3f} ({m['correct']}/{m['links']}) gap_R={m['gap_R']:.3f} "
              f"({m['closed']}/{m['gaps']}, deferred {m['deferred']}) F={m['F']:.3f} "
              f"links/item={m['links_per_item']:.1f} [{bm}] | lr={sched.get_last_lr()[0]:.2e} "
              f"{time.time() - t0:.0f}s", flush=True)
        ck = dict(model=model.state_dict(), epoch=ep, val=m, **meta)
        torch.save(ck, args.out + ".last")
        if m["F"] > best:
            best = m["F"]; torch.save(ck, args.out)
            print(f"   saved best F={best:.4f} -> {args.out}", flush=True)
    print(f"done best F={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
