"""Train the 2D DMRF-UNet baseline: one B-scan row -> that row's z-x occupancy slice.

For evaluation the 16 row slices are interpolated along y into a 48x64x64 volume and scored with
the same Dice as the 3D models (2D per-row versus 3D context).

usage: python -m topocognnet.baselines.dmrf_unet.train --splits SPLITS.json --epochs 60 --out runs/dmrf2d.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[3]
from topocognnet.baselines.dmrf_unet.model import DMRFUNet2D
from topocognnet.reconstructor.data.dataset import load_ascan

ROW_YVOX = [i * 4 for i in range(16)]                     # SCAN_STEP_Y 0.02 / 5mm


class RowBscan(Dataset):
    def __init__(self, splits_json, split, t_crop=656, stride=1, limit=0):
        d = json.loads(Path(splits_json).read_text())
        dirs = [Path(p) for p in d[split]]
        dirs = [p if p.is_absolute() else ROOT / p for p in dirs]
        if stride > 1:
            dirs = dirs[::stride]
        self.dirs = [p for p in dirs if (p / "physics" / "scan.h5").exists()]
        if limit:
            self.dirs = self.dirs[:limit]
        self.t_crop = t_crop

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, i):
        d = self.dirs[i]
        a = load_ascan(d / "physics" / "scan.h5", self.t_crop)[0]  # (16,16,T)
        x = torch.from_numpy(np.ascontiguousarray(a)).float()
        x = x / x.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        x = x.permute(0, 2, 1)[:, None]                          # (16,1,T,16), vertical axis = time
        x = F.interpolate(x, size=(128, 128), mode="bilinear",
                          align_corners=False)
        with np.load(d / "dense" / "labels.npz") as z:
            s = (z["S_gt"] == 1).astype(np.float32)              # (48,64,64)
        y = torch.from_numpy(s[:, ROW_YVOX, :]).permute(1, 0, 2)[:, None]
        return x, y, torch.from_numpy(s)                         # (16,1,48,64)


def _flat(x, y):
    return x.reshape(-1, *x.shape[2:]), y.reshape(-1, *y.shape[2:])


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    lossfn = nn.BCEWithLogitsLoss()
    tot = n = inter = s_p = s_g = 0.0
    for x, y, vol in dl:
        xf, yf = _flat(x.to(device), y.to(device))
        logit = model(xf)
        tot += float(lossfn(logit, yf)) * len(xf); n += len(xf)
        # interpolate the 16 slices back to a (48,64,64) volume, as for the 3D models
        B = x.shape[0]
        sl = torch.sigmoid(logit).reshape(B, 16, 48, 64)         # (B,16,48,64)
        v = sl.permute(0, 2, 1, 3)[:, None]                      # (B,1,48,16,64)
        v = F.interpolate(v, size=(48, 64, 64), mode="trilinear",
                          align_corners=True)[:, 0]
        p = (v > 0.5).float().cpu()
        g = vol.float()
        inter += float((p * g).sum()); s_p += float(p.sum()); s_g += float(g.sum())
    return tot / max(n, 1), 2 * inter / max(s_p + s_g, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", choices=["dmrf2d", "unet2d"], default="dmrf2d",
                    help="dmrf2d = DMRF-UNet port; unet2d = generic 2D U-Net"
                         " (MONAI BasicUNet) on the same per-row pipeline")
    ap.add_argument("--splits", default="configs/splits/patches.json")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4, help="samples per batch (x16 rows)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-decay", type=float, default=0.98)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-limit", type=int, default=500)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.arch == "unet2d":
        import torch.nn as _nn
        import torch.nn.functional as _F
        from monai.networks.nets import BasicUNet

        class _UNet2DRow(_nn.Module):
            def __init__(self):
                super().__init__()
                self.net = BasicUNet(spatial_dims=2, in_channels=1,
                                     out_channels=1,
                                     features=(32, 64, 128, 256, 512, 32))

            def forward(self, x):
                return _F.interpolate(self.net(x), size=(48, 64),
                                      mode="bilinear", align_corners=False)
        model = _UNet2DRow().to(device)
    else:
        model = DMRFUNet2D().to(device)
    print(f"[{args.arch}] {sum(p.numel() for p in model.parameters())/1e6:.2f}M "
          f"params bs={args.batch_size}x16 rows {device}", flush=True)
    if args.smoke:
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        for step in range(2):
            x = torch.rand(8, 1, 128, 128, device=device)
            y = (torch.rand(8, 1, 48, 64, device=device) > 0.9).float()
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            print(f"[smoke] step {step} loss={loss.item():.4f}", flush=True)
        print("smoke OK"); return

    ds = RowBscan(args.splits, "train")
    val_dirs = ds.dirs[::29][: args.eval_limit]
    val_set = set(map(str, val_dirs))
    ds.dirs = [d for d in ds.dirs if str(d) not in val_set]
    vds = RowBscan(args.splits, "train")
    vds.dirs = val_dirs
    print(f"[val-carve] {len(val_dirs)} from train (no heavy, no test)", flush=True)
    dtr = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                     num_workers=args.workers, pin_memory=True, drop_last=True)
    dte = DataLoader(vds, batch_size=args.batch_size, num_workers=2)
    print(f"train={len(dtr.dataset)} test_sub={len(dte.dataset)}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, args.lr_decay)
    lossfn = nn.BCEWithLogitsLoss()
    best = -1.0
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); tot = n = 0.0
        for x, y, _ in dtr:
            xf, yf = _flat(x.to(device, non_blocking=True),
                           y.to(device, non_blocking=True))
            loss = lossfn(model(xf), yf)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(xf); n += len(xf)
        sched.step()
        vloss, vdice = evaluate(model, dte, device)
        print(f"ep {ep:3d} train={tot/max(n,1):.4f} val={vloss:.4f} "
              f"val_dice={vdice:.4f} {time.time()-t0:.0f}s", flush=True)
        if vdice > best:
            best = vdice
            torch.save({"model": model.state_dict(), "arch": args.arch,
                        "dice": best, "epoch": ep}, args.out)
    print(f"DONE {args.arch} best_dice={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
