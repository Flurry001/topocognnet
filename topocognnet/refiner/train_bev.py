"""Train the Graph Refiner completion stage (Completer): pool item -> BEV raster -> 2D U-Net -> cl/junc/del heads.

Loss: masked BCE (4x gap weight) + Dice on the centerline head, pos-weighted BCE + Dice on the
junction head, BCE on the deletion head. The best epoch is chosen by validation centerline Dice.

  python -m topocognnet.refiner.train_bev \
      --pools runs/refiner/reconstructor/pool.pkl --epochs 16 --attr \
      --preserve 2.0 --del-cw 2.0 [--cldice 0.3] --out runs/refiner/reconstructor/completer_init.pt
"""
from __future__ import annotations

import argparse
import math
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from .bev import (IN_CH, IN_CH_LEAN, IN_CH_TOPO, IN_CH_V1, IN_CH_V2, LEAN_FROM_FULL, NZ,
                  OUT_CH, OUT_CH_V2, TOPO_FROM_FULL, build_targets_bev, build_terminal_bev,
                  mask_clean_item, rasterize_bev_input, survey_field, synth_field)

PRESERVE_W = 0.5     # weight of the preserve term (used when --preserve > 0)
GAP_W_PRE = float(__import__("os").environ.get("GAP_W_PRE", 8.0))      # gap weight during mask pretraining (4 on the standard pool)
CONF_HI = 0.9        # confidence threshold of the preserve term


def model_in_ch(v2=False, field=False, attr=False, lean=False, topo=False) -> int:
    """Number of input channels for the chosen input layout."""
    if v2 or field:
        return IN_CH_V2
    if topo:
        return IN_CH_TOPO
    if lean:
        return IN_CH_LEAN
    return IN_CH if attr else IN_CH_V1


def _first_conv_key(msd, in_ch):
    """Key of the first conv weight: the only 4D weight with in_ch input channels."""
    ks = [k for k, v in msd.items() if hasattr(v, "dim") and v.dim() == 4 and v.shape[1] == in_ch]
    if len(ks) != 1:
        raise RuntimeError(f"[init] no unique first conv layer (in_ch={in_ch}): {ks}")
    return ks[0]


def load_init(model, path, device, lean=False, topo=False, src_layout="auto"):
    """Initialize from a checkpoint, adapting the first conv layer to the input layout.

    lean: crop a 30-channel first layer to the lean channels (LEAN_FROM_FULL).
    topo: the channel meaning changes, so copy explicitly. src_layout full (30 channels) takes
    TOPO_FROM_FULL, lean (27) takes the first 27, topo loads as is; the three new topology planes
    start at zero. auto picks lean for 27 channels and full for 30."""
    sd = torch.load(path, map_location=device)
    msd = model.state_dict()
    cut = []
    if topo:
        k = _first_conv_key(msd, IN_CH_TOPO)
        v = sd[k]
        src = int(v.shape[1])
        lay = src_layout
        if lay == "auto":
            lay = {IN_CH_LEAN: "lean", IN_CH: "full"}.get(src)
            if lay is None:
                raise RuntimeError(f"[init] checkpoint first layer has {src} input channels, cannot infer the layout")
        if lay != "topo":
            take = TOPO_FROM_FULL if lay == "full" else list(range(IN_CH_LEAN))
            if src != (IN_CH if lay == "full" else IN_CH_LEAN):
                raise RuntimeError(f"[init] --init-layout {lay} does not match checkpoint channels {src}")
            w = torch.zeros_like(msd[k])
            w[:, :IN_CH_LEAN] = v[:, take]
            sd[k] = w
            cut.append(f"{k} {tuple(v.shape)}[{lay}] -> {tuple(w.shape)}[topo] "
                       f"first 27 channels copied, new planes (27,28,29) zeroed")
    for k, v in list(sd.items()):
        if k not in msd or not hasattr(v, "shape") or tuple(v.shape) == tuple(msd[k].shape):
            continue
        want, have = tuple(msd[k].shape), tuple(v.shape)
        if (lean and v.dim() == 4 and have[1] == IN_CH and want[1] == IN_CH_LEAN
                and have[0] == want[0] and have[2:] == want[2:]):
            sd[k] = v[:, LEAN_FROM_FULL].clone()
            cut.append(f"{k} {have}->{want}")
        else:
            raise RuntimeError(f"[init] {k} shape mismatch, cannot crop: ckpt {have} vs model {want}")
    model.load_state_dict(sd)
    return cut


class BevDS(Dataset):
    def __init__(self, items, v2=False, field=False, attr=False, soft_del=False, lean=False,
                 spur_w=1.0, topo=False):
        self.items = items
        self.v2 = v2
        self.field = field or v2
        self.attr = attr
        self.soft_del = soft_del
        self.lean = lean
        self.spur_w = spur_w
        self.topo = topo

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self._build(self.items[i], i)

    def _build(self, it, i):
        x = rasterize_bev_input(it["noisy"], lean=self.lean, topo=self.topo)
        if not self.field and not self.attr and not self.lean:
            x = np.ascontiguousarray(x[:IN_CH_V1])          # base layout
        t = build_targets_bev(it, soft_del=self.soft_del, spur_w=self.spur_w)
        if self.field:
            if it.get("mode") == "survey" and it.get("map"):
                fld = survey_field(it["map"])
            else:
                fld = synth_field(it, np.random.default_rng(
                    (torch.initial_seed() + i) % (2 ** 31)))
            x = np.concatenate([x, fld], 0)
        if self.v2:
            t["y"] = np.concatenate([t["y"], build_terminal_bev(it)], 0)
        return {"x": torch.from_numpy(x), "y": torch.from_numpy(t["y"]),
                "m": torch.from_numpy(t["m"]), "w": torch.from_numpy(t["w"]),
                "c": torch.from_numpy(t["c"]), "occ": torch.from_numpy(t["occ"]),
                "wd": torch.from_numpy(t["wd"])}


class MaskDS(BevDS):
    """Mask pretraining set: a fresh self-occlusion sample from item["clean"] on every draw."""

    def __getitem__(self, i):
        rng = np.random.default_rng((torch.initial_seed() + 9973 * i) % (2 ** 31))
        return self._build(mask_clean_item(self.items[i], rng), i)


def gap_recall(out, b, thr=0.5):
    """Centerline recall inside gaps (w>0). Returns (hits, total)."""
    g = (b["y"][:, :NZ] > 0.5) & (b["w"] > 0) & (b["m"] > 0.5)
    hit = ((torch.sigmoid(out[:, :NZ]) > thr) & g).sum()
    return float(hit), float(g.sum())


def _dice(logit, tgt, m, eps=1.0):
    p = torch.sigmoid(logit) * m
    t = tgt * m
    return 1 - (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)


# soft-clDice (Shit et al., CVPR 2021)
def _soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img):
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_open(img):
    return _soft_dilate(_soft_erode(img))


def soft_skel(img, iters=3):
    """2D soft skeleton by iterated min/max pooling. img (N,1,H,W) in [0,1]."""
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice(prob, tgt, m, iters=3, chunk=8, eps=1.0):
    """soft-clDice with each depth bin of (B,NZ,H,W) treated as a 2D image.

    Depth bins run in chunks with activation checkpointing to save memory.
    Returns (1 - clDice as loss, clDice value)."""
    B, C, H, W = prob.shape
    p = (prob * m).reshape(B * C, 1, H, W)
    t = (tgt * m).reshape(B * C, 1, H, W)
    tp = tp_n = ts = ts_n = 0.0
    for s in range(0, B * C, chunk):
        pc, tc = p[s:s + chunk], t[s:s + chunk]
        if pc.requires_grad:
            sp = checkpoint(soft_skel, pc, iters, use_reentrant=False)
        else:
            sp = soft_skel(pc, iters)
        with torch.no_grad():
            st = soft_skel(tc, iters)
        tp = tp + (sp * tc).sum(); tp_n = tp_n + sp.sum()
        ts = ts + (st * pc).sum(); ts_n = ts_n + st.sum()
    tprec = (tp + eps) / (tp_n + eps)
    tsens = (ts + eps) / (ts_n + eps)
    cld = 2 * tprec * tsens / (tprec + tsens)
    return 1 - cld, float(cld)


def loss_fn(out, b, gap_w=4.0, v2=False, alpha=0.0, del_cw=0.0, cldice_w=0.0, gap_focus=0.0,
            gap_dice=False, del_mult=1.0):
    """Completer loss. alpha adds confidence weighting and the preserve term, del_cw weights the
    deletion head by (1+k*c), cldice_w adds soft-clDice. parts["dl%"] is the deletion head share."""
    m = b["m"]                                   # (B,1,H,W)
    cl_l, cl_t = out[:, :NZ], b["y"][:, :NZ]
    # v2: weight deeper bins up to 3x
    if v2:
        zw = torch.linspace(1.0, 3.0, NZ, device=out.device)[None, :, None, None]
    else:
        zw = 1.0
    j_l, j_t = out[:, NZ], b["y"][:, NZ]
    d_l, d_t = out[:, NZ + 1], b["y"][:, NZ + 1]
    c, occ = b.get("c"), b.get("occ")            # (B,1,H,W)
    if gap_focus > 0:
        # Loss mainly on occluded areas (as in MAE); on the whole map the model learns to copy
        # its input. gap_focus is the residual weight elsewhere.
        w = m * (gap_focus + gap_w * b["w"])
    else:
        w = m * (1 + gap_w * b["w"])
    if alpha > 0 and c is not None:
        w = w + m * alpha * c * occ
    cl = (F.binary_cross_entropy_with_logits(cl_l, cl_t, reduction="none")
          * w * zw).sum() / (w * (zw if v2 else 1.0)
                             ).sum().clamp_min(1) / (1 if v2 else NZ)
    cl = cl + _dice(cl_l, cl_t, m)
    _srw = float(__import__("os").environ.get("SR_W", "0"))
    if _srw > 0:                            # Skeleton Recall (ECCV 2024): penalizes misses only
        sk = cl_t * m                       # the cl target is already a skeleton
        if float(sk.sum()) > 0:
            cl = cl + _srw * (1.0 - (torch.sigmoid(cl_l) * sk).sum() / sk.sum())
    if gap_dice:                           # extra Dice on gaps, a small share of the map
        gm = m * (b["w"] > 0).float()
        if float(gm.sum()) > 0:
            cl = cl + _dice(cl_l, cl_t, gm)
    jb = F.binary_cross_entropy_with_logits(
        j_l, j_t, reduction="none",
        pos_weight=torch.tensor(30.0, device=out.device))
    j = (jb * m[:, 0]).sum() / m.sum().clamp_min(1) + _dice(j_l, j_t, m[:, 0])
    dl = F.binary_cross_entropy_with_logits(d_l, d_t, reduction="none")
    sw = b.get("wd")                       # (B,1,H,W) spur weights, or (B,1,1,1) ones when off
    sw = 1.0 if sw is None else sw[:, 0]
    if del_cw > 0 and c is not None:
        dw = m[:, 0] * (1 + del_cw * c[:, 0]) * sw
    else:
        dw = m[:, 0] * sw
    dl = (dl * dw).sum() / dw.sum().clamp_min(1)
    d_contrib = 0.5 * del_mult * dl
    total = cl + 0.5 * j + d_contrib
    parts = {"cl": float(cl), "j": float(j), "dl": float(dl)}
    if alpha > 0 and c is not None:
        # Preserve term: keep high-confidence input pixels where the clean target agrees
        x_occ = b["x"][:, :NZ]
        gate = (c >= CONF_HI) & (occ > 0.5)                       # (B,1,H,W)
        pm = (gate & (cl_t > 0.5) & (x_occ > 0.5)).float() * m     # (B,NZ,H,W)
        npx = pm.sum()
        if npx > 0:
            pres = (F.binary_cross_entropy_with_logits(cl_l, x_occ, reduction="none")
                    * pm).sum() / npx
            total = total + PRESERVE_W * pres
            parts["preserve"] = float(pres)
    if cldice_w > 0:
        cld_loss, _ = soft_cldice(torch.sigmoid(cl_l), cl_t, m)
        total = total + cldice_w * cld_loss
        parts["cldice"] = float(cld_loss)
    if v2:
        tm_l, tm_t = out[:, NZ + 2:NZ + 5], b["y"][:, NZ + 2:NZ + 5]
        sup = tm_t.sum(1, keepdim=True) > 0          # supervised only at labelled endpoints
        if sup.any():
            tm = F.cross_entropy(tm_l.permute(0, 2, 3, 1)[sup[:, 0]],
                                 tm_t.argmax(1)[sup[:, 0]])
            total = total + 0.3 * tm
            parts["tm"] = float(tm)
    parts["dl%"] = float(d_contrib) / max(float(total), 1e-9)
    return total, parts


@torch.no_grad()
def evaluate(model, dl, device, v2=False, **lk):
    """Returns (val loss, cl Dice@0.5, soft-clDice, gap recall)."""
    model.eval()
    tot = n = 0.0
    inter = s_p = s_g = 0.0
    cld_sum = 0.0
    gh = gt = 0.0
    for b in dl:
        b = {k: v.to(device) for k, v in b.items()}
        out = model(b["x"])
        L, _ = loss_fn(out, b, v2=v2, **lk)
        tot += float(L); n += 1
        prob = torch.sigmoid(out[:, :NZ])
        p = (prob > 0.5).float() * b["m"][:, :1]
        g = b["y"][:, :NZ] * b["m"][:, :1]
        inter += float((p * g).sum()); s_p += float(p.sum()); s_g += float(g.sum())
        cld_sum += soft_cldice(prob, b["y"][:, :NZ], b["m"])[1]
        h, t = gap_recall(out, b); gh += h; gt += t
    return (tot / max(n, 1), 2 * inter / max(s_p + s_g, 1.0), cld_sum / max(n, 1),
            gh / max(gt, 1.0))


def train_phase(model, opt, dtr, dva, epochs, device, lk, gap_w, save_path, tag, v2=False,
                save_best=True, gap_focus=0.0, gap_dice=False):
    """One training phase. Saves the best val cl Dice if save_best, else the last weights."""
    best = -1.0
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = n = 0.0
        parts_acc = {}; gh = gt = 0.0
        for b in dtr:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            out = model(b["x"])
            L, parts = loss_fn(out, b, gap_w=gap_w, v2=v2, gap_focus=gap_focus,
                               gap_dice=gap_dice, **lk)
            opt.zero_grad(); L.backward(); opt.step()
            tot += float(L); n += 1
            for k, v in parts.items():
                parts_acc[k] = parts_acc.get(k, 0.0) + v
            with torch.no_grad():
                h, t = gap_recall(out, b); gh += h; gt += t
        vloss, vdice, vcld, vgap = evaluate(model, dva, device, v2=v2, gap_w=gap_w, **lk)
        ps = " ".join(f"{k}={v/max(n,1):.3f}" for k, v in parts_acc.items())
        print(f"[{tag} {ep:3d}] train={tot/max(n,1):.4f} ({ps}) gap_recall={gh/max(gt,1):.3f} "
              f"| val={vloss:.4f} cl_dice={vdice:.4f} soft_cldice={vcld:.4f} "
              f"gap_recall={vgap:.3f} {time.time()-t0:.0f}s", flush=True)
        if save_best and vdice > best:
            best = vdice
            torch.save(model.state_dict(), save_path)
            print("  *saved", flush=True)
    if not save_best and epochs > 0:
        torch.save(model.state_dict(), save_path)
        print(f"  *saved {save_path}", flush=True)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pools", default="runs/refiner/reconstructor/pool.pkl")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--v2", action="store_true",
                    help="field evidence channels + strip pooling U-Net + terminal head + depth weighting")
    ap.add_argument("--field", action="store_true",
                    help="base model plus field evidence channels (fused field on survey pairs, calibrated synthetic field otherwise)")
    ap.add_argument("--attr", action="store_true",
                    help="confidence/p_low input planes (IN_CH=NZ+6); the loss uses c/occ")
    ap.add_argument("--lean", action="store_true",
                    help="lean input layout (IN_CH_LEAN=NZ+3=27) without the radius/tangent planes. "
                         "Implies --attr; --init with a 30-channel checkpoint crops the first layer")
    ap.add_argument("--topo", action="store_true",
                    help="topology layout (IN_CH_TOPO=NZ+6=30): 27 lean channels + 3 topology planes "
                         "(27 endpoint proximity, 28 distance to border, 29 illegal endpoint proximity). Implies --attr and --lean; "
                         "--init copies the first 27 channels of a 30- or 27-channel checkpoint and zeroes the new planes")
    ap.add_argument("--init-layout", default="auto", choices=["auto", "full", "lean", "topo"],
                    help="with --topo, the channel layout of the --init checkpoint (auto: 27->lean, 30->full)")
    ap.add_argument("--soft-del", action=argparse.BooleanOptionalAction, default=None,
                    help="soft deletion target (linear over 1-4 cm from the clean line); on by default with --attr")
    ap.add_argument("--preserve", type=float, default=2.0,
                    help="alpha: cl BCE weight m*(1+4*gap+alpha*c*occ) plus a 0.5x preserve term; 0 disables (only with --attr)")
    ap.add_argument("--del-cw", type=float, default=2.0,
                    help="k: deletion head BCE weight (1+k*c); 0 disables (only with --attr)")
    ap.add_argument("--spur-w", type=float, default=1.0,
                    help="extra deletion head weight on spur pixels (arc < 0.5 m with a dangling end, bev.spur_edge_flags); "
                         "1.0 = no weighting. Uses geometry only, so it also works on predicted surveys")
    ap.add_argument("--del-mult", type=float, default=1.0,
                    help="overall deletion head multiplier in the total loss (coefficient 0.5*M); 1.0 = default. "
                         "Independent of --del-cw")
    ap.add_argument("--cldice", type=float, default=0.0,
                    help="soft-clDice weight W (0 disables, 0.3 recommended)")
    ap.add_argument("--gap-focus", type=float, default=0.05,
                    help="mask pretraining: residual weight outside occluded areas (MAE style); 0 = whole map weighted equally")
    ap.add_argument("--mask-pretrain", type=int, default=0,
                    help="pretrain N epochs on self-occlusion samples (mask_clean_item, 8x gap weight), then fine-tune on the pool for --epochs")
    ap.add_argument("--init", default=None,
                    help="initialize from an existing checkpoint")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.topo:
        if args.v2 or args.field:
            raise SystemExit("--topo is incompatible with --v2/--field (they use the IN_CH_V2 layout)")
        args.lean = True          # topo = lean 27 channels + 3 topology planes
    if args.lean:
        args.attr = True          # the lean layout still carries confidence/p_low
    device = "cuda" if torch.cuda.is_available() else "cpu"
    soft_del = args.attr if args.soft_del is None else bool(args.soft_del)
    lk = dict(alpha=args.preserve if args.attr else 0.0,
              del_cw=args.del_cw if args.attr else 0.0,
              cldice_w=args.cldice, del_mult=args.del_mult)
    in_ch = model_in_ch(args.v2, args.field, args.attr, args.lean, args.topo)
    if args.v2:
        from .bev_unet import BevUNet
        model = BevUNet(in_ch, OUT_CH_V2).to(device)
    else:
        from monai.networks.nets import BasicUNet
        model = BasicUNet(spatial_dims=2, in_channels=in_ch, out_channels=OUT_CH,
                          features=(32, 64, 128, 256, 512, 32)).to(device)
    tag = ("2" if args.v2 else ("1f" if args.field else "")) + \
          ("+attr" if args.attr else "") + ("+lean" if args.lean and not args.topo else "") + \
          ("+topo" if args.topo else "") + ("+cld" if args.cldice > 0 else "")
    print(f"[bev{tag}] {sum(p.numel() for p in model.parameters())/1e6:.2f}M in={in_ch} "
          f"out={OUT_CH_V2 if args.v2 else OUT_CH} {device} soft_del={soft_del} {lk}", flush=True)
    if args.init:
        cut = load_init(model, args.init, device, lean=args.lean and not args.topo,
                        topo=args.topo, src_layout=args.init_layout)
        print(f"[init] loaded {args.init}"
              + (f" | cropped first layer input channels {LEAN_FROM_FULL[:3]}..{LEAN_FROM_FULL[-2:]}: "
                 + "; ".join(cut) if cut else ""), flush=True)
    P = pickle.load(open(args.pools, "rb"))
    train, val = P["train"], P["val"]
    if args.limit:
        train, val = train[:args.limit], val[:max(4, args.limit // 10)]
    ds_kw = dict(v2=args.v2, field=args.field, attr=args.attr, soft_del=soft_del,
                 lean=args.lean, spur_w=args.spur_w, topo=args.topo)
    gap_w_main = 4.0
    if args.smoke:
        torch.manual_seed(0)                      # reproducible MaskDS samples
        if args.mask_pretrain:
            ds = MaskDS(train[:2], **ds_kw); gap_w_s = GAP_W_PRE
            mk = mask_clean_item(train[0], np.random.default_rng(0))
            gl = [float(np.sum(np.linalg.norm(np.diff(np.asarray(er["pts"]), axis=0), axis=1)))
                  for er in mk["info"]["erased"]]
            print(f"[smoke/mask] gaps={len(gl)} len={[round(g, 2) for g in gl]} "
                  f"edges={len(mk['noisy']['edges'])} nodes={len(mk['noisy']['nodes'])} "
                  f"conf={[round(e['confidence'], 3) for e in mk['noisy']['edges'][:6]]}")
        else:
            ds = BevDS(train[:2], **ds_kw); gap_w_s = gap_w_main
        b = {k: v[None].to(device) for k, v in ds[0].items()}
        out = model(b["x"])
        L, parts = loss_fn(out, b, gap_w=gap_w_s, v2=args.v2, **lk)
        L.backward()
        gh, gt = gap_recall(out, b)
        print(f"[smoke] gap px(target)={int(gt)} gap_recall(untrained)={gh/max(gt,1):.3f} "
              f"w>0 px={int((b['w'] > 0).sum())}")
        gn = math.sqrt(sum(float(p.grad.norm()) ** 2 for p in model.parameters()
                           if p.grad is not None))
        finite = math.isfinite(float(L)) and math.isfinite(gn) and \
            all(math.isfinite(v) for v in parts.values())
        yd = b["y"][0, NZ + 1]; on = b["occ"][0, 0] > 0
        print(f"[smoke] x={tuple(b['x'].shape)} out={tuple(out.shape)} loss={float(L):.3f} "
              f"{ {k: round(v, 4) for k, v in parts.items()} } grad_norm={gn:.3f} finite={finite}")
        # sanity check of the spur flags and their deletion targets
        from .bev import spur_edge_flags
        sp = (b["wd"][0, 0] > 1.0) if b["wd"].shape[-1] > 1 \
            else torch.zeros_like(yd, dtype=torch.bool)
        nsp = on & ~sp
        print(f"[smoke/spur] spur_w={args.spur_w} del_mult={args.del_mult} "
              f"spur_px={int(sp.sum())} on-stroke_px={int(on.sum())} "
              f"y_del@spur={float(yd[sp].mean()) if int(sp.sum()) else float('nan'):.3f} "
              f"y_del@rest={float(yd[nsp].mean()) if int(nsp.sum()) else float('nan'):.3f} "
              f"dl%={parts['dl%']:.4f}")
        if args.topo:
            from .bev import (CH_BND_TOPO, CH_END_TOPO, CH_ILL_TOPO, EDGE_OK, _edge_dist,
                              deg1_endpoints)
            xt = b["x"][0]
            print(f"[smoke/topo] end[{float(xt[CH_END_TOPO].min()):.3f},{float(xt[CH_END_TOPO].max()):.3f}] "
                  f"mean={float(xt[CH_END_TOPO].mean()):.3f} | "
                  f"bnd[{float(xt[CH_BND_TOPO].min()):.3f},{float(xt[CH_BND_TOPO].max()):.3f}] | "
                  f"ill[{float(xt[CH_ILL_TOPO].min()):.3f},{float(xt[CH_ILL_TOPO].max()):.3f}] "
                  f"mean={float(xt[CH_ILL_TOPO].mean()):.3f}")
            tot_e = tot_i = 0
            for it in train[:60]:
                e = deg1_endpoints(it["noisy"])
                tot_e += len(e)
                tot_i += int((_edge_dist(e) > EDGE_OK).sum()) if len(e) else 0
            print(f"[smoke/topo] degree-1 endpoints in 60 pool maps {tot_e}, illegal (>{EDGE_OK*100:.0f}cm from border) "
                  f"{tot_i} ({tot_i/max(tot_e,1):.0%})")
        agg = {}
        for it in train[:60]:
            f = spur_edge_flags(it["noisy"])
            k = str(it.get("mode"))
            a = agg.setdefault(k, [0, 0, 0])
            a[0] += 1; a[1] += int(f.sum()); a[2] += len(f)
        print("[smoke/spur] spur share in pool " + " ".join(
            f"{k}:{v[1]}/{v[2]}({v[1]/max(v[2],1):.1%},n={v[0]})" for k, v in sorted(agg.items())))
        print(f"[smoke] y_del on-stroke: mean={float(yd[on].mean()):.3f} "
              f"frac(0,1)={float(((yd[on] > 0) & (yd[on] < 1)).float().mean()):.3f} "
              f"| c on-stroke mean={float(b['c'][0, 0][on].mean()):.3f} "
              f"| val soft-clDice(untrained)={soft_cldice(torch.sigmoid(out[:, :NZ]).detach(), b['y'][:, :NZ], b['m'])[1]:.4f}")
        return
    dva = DataLoader(BevDS(val, **ds_kw), batch_size=args.batch_size,
                     num_workers=min(4, args.workers), pin_memory=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.mask_pretrain > 0:
        # Stage 1: self-occlusion pretraining, saved to <out>.pre; stage 2 continues from it
        dpre = DataLoader(MaskDS(train, **ds_kw), batch_size=args.batch_size,
                          shuffle=True, num_workers=args.workers, pin_memory=True,
                          drop_last=True)
        print(f"[mask-pretrain] {args.mask_pretrain} epochs on {len(train)} clean maps, "
              f"gap_w={GAP_W_PRE}", flush=True)
        train_phase(model, opt, dpre, dva, args.mask_pretrain, device, lk, GAP_W_PRE,
                    args.out + ".pre", "pre", v2=args.v2, save_best=False,
                    gap_focus=args.gap_focus, gap_dice=True)
        if args.epochs <= 0:
            torch.save(model.state_dict(), args.out)
            print(f"BEV_DONE pretrain-only -> {args.out}", flush=True)
            return
    dtr = DataLoader(BevDS(train, **ds_kw), batch_size=args.batch_size,
                     shuffle=True, num_workers=args.workers, pin_memory=True,
                     drop_last=True)
    best = train_phase(model, opt, dtr, dva, args.epochs, device, lk, gap_w_main, args.out,
                       "ep", v2=args.v2, save_best=True)
    print(f"BEV_DONE best_cl_dice={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
