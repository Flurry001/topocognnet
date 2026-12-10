"""Shared trainer for the voxel baselines (BPA or C-scan -> occupancy), same protocol as 3DInvNet.

Models come from models.build(--arch) and output logits; per-epoch validation uses an evenly
spaced subset carved from the training split (--eval-limit).

usage: python -m topocognnet.baselines.vox_zoo.train --arch swinunetr --splits SPLITS.json --epochs 60 --out runs/swinunetr.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[3]
PIPE_CLASS = 1

from topocognnet.baselines.vox_zoo.models import PAD64, build, crop48, pad64


class BpaOcc(Dataset):
    """--input bpa: migrated BPA volume. --input cscan: raw time-domain volume as in 3DInvNet,
    16x16x501 resized to the 48x64x64 output grid (alignment only, no new information).
    """

    def __init__(self, splits_json, split, limit=0, stride=1, mode="bpa",
                 t_crop=656):
        d = json.loads(Path(splits_json).read_text())
        dirs = [Path(p) for p in d[split]]
        dirs = [p if p.is_absolute() else ROOT / p for p in dirs]
        if stride > 1:
            dirs = dirs[::stride]
        self.mode, self.t_crop = mode, t_crop
        need = ("dense/bpa.npy" if mode == "bpa" else "physics/scan.h5")
        self.dirs = [p for p in dirs if (p / need).exists()
                     and (p / "dense" / "labels.npz").exists()]
        cov = len(self.dirs) / max(len(dirs), 1)
        if cov < 0.95:
            raise RuntimeError(f"split={split}: {need} coverage {cov:.0%} < 95%")
        if limit:
            self.dirs = self.dirs[:limit]

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, i):
        d = self.dirs[i]
        if self.mode == "bpa":
            x = torch.from_numpy(np.load(d / "dense" / "bpa.npy")
                                 .astype(np.float32))[None]
        else:
            from topocognnet.reconstructor.data.dataset import load_ascan
            a = load_ascan(d / "physics" / "scan.h5", self.t_crop)[0]  # (y,x,T)
            t = torch.from_numpy(np.ascontiguousarray(a)).float()
            t = t / t.abs().max().clamp_min(1e-6)
            t = t.permute(2, 0, 1)[None, None]                # (1,1,T,16,16)
            x = torch.nn.functional.interpolate(
                t, size=(48, 64, 64), mode="trilinear",
                align_corners=False)[0]                        # (1,48,64,64)
        with np.load(d / "dense" / "labels.npz") as z:
            y = (z["S_gt"] == PIPE_CLASS).astype(np.float32)
        return x, torch.from_numpy(y)[None]


@torch.no_grad()
def evaluate(model, dl, device, pad):
    model.eval()
    lossfn = nn.BCEWithLogitsLoss()
    tot = n = 0.0
    inter = s_p = s_g = 0.0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        logit = model(pad64(x)) if pad else model(x)
        if pad:
            logit = crop48(logit)
        tot += float(lossfn(logit, y)) * len(x); n += len(x)
        p = (torch.sigmoid(logit) > 0.5).float()
        inter += float((p * y).sum()); s_p += float(p.sum()); s_g += float(y.sum())
    dice = 2 * inter / max(s_p + s_g, 1.0)
    return tot / max(n, 1), dice


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", required=True)
    ap.add_argument("--input", choices=["bpa", "cscan"], default="bpa",
                    help="bpa = migrated image volume; cscan = raw time-domain volume (as in 3DInvNet)")
    ap.add_argument("--splits", default="configs/splits/patches.json")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = per-architecture default")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-decay", type=float, default=0.98)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-limit", type=int, default=500)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(args.arch).to(device)
    pad = args.arch in PAD64
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    bs = args.batch_size or {"unet3d": 8, "transunet3d": 8,
                             "swinunetr": 4, "unetrpp": 4}.get(args.arch, 4)
    print(f"[{args.arch}] {n_par:.2f}M params  bs={bs}  pad64={pad}  {device}",
          flush=True)

    if args.smoke:
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        for step in range(2):
            x = torch.rand(1, 1, 48, 64, 64, device=device)
            y = (torch.rand(1, 1, 48, 64, 64, device=device) > 0.9).float()
            logit = model(pad64(x)) if pad else model(x)
            if pad:
                logit = crop48(logit)
            loss = nn.functional.binary_cross_entropy_with_logits(logit, y)
            opt.zero_grad(); loss.backward(); opt.step()
            print(f"[smoke] step {step} loss={loss.item():.4f} "
                  f"out={tuple(logit.shape)}", flush=True)
        print("smoke OK"); return

    ds = BpaOcc(args.splits, "train", mode=args.input)
    # checkpoint selection uses a split carved from train; test data never enters training
    val_dirs = ds.dirs[::29][: args.eval_limit]
    val_set = set(map(str, val_dirs))
    ds.dirs = [d for d in ds.dirs if str(d) not in val_set]
    vds = BpaOcc(args.splits, "train", mode=args.input)
    vds.dirs = val_dirs
    print(f"[val-carve] {len(val_dirs)} from train (no heavy, no test)", flush=True)
    dtr = DataLoader(ds, batch_size=bs, shuffle=True,
                     num_workers=args.workers, pin_memory=True, drop_last=True)
    dte = DataLoader(vds, batch_size=bs, num_workers=2, pin_memory=True)
    print(f"train={len(dtr.dataset)} val={len(dte.dataset)}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, args.lr_decay)
    lossfn = nn.BCEWithLogitsLoss()
    best = -1.0
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); tot = n = 0.0
        for x, y in dtr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logit = model(pad64(x)) if pad else model(x)
            if pad:
                logit = crop48(logit)
            loss = lossfn(logit, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(x); n += len(x)
        sched.step()
        vloss, vdice = evaluate(model, dte, device, pad)
        print(f"ep {ep:3d} train={tot/max(n,1):.4f} val={vloss:.4f} "
              f"val_dice={vdice:.4f} {time.time()-t0:.0f}s", flush=True)
        if vdice > best:
            best = vdice
            torch.save({"model": model.state_dict(), "arch": args.arch,
                        "input": args.input, "dice": best, "epoch": ep},
                       args.out)
    print(f"DONE {args.arch} input={args.input} best_dice={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
