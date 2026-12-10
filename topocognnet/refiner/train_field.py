"""Train the Field Refiner: occupancy field (24,800,800) -> U-Net -> occupancy field.

The voxel-only control for the Graph Refiner: no topology channels or heads. Training pairs are
(corrupt_field(clean), clean) with clean rendered from ground-truth pipes; loss is BCE + soft Dice.

  python -m topocognnet.refiner.train_field \
      --pools runs/refiner/reconstructor/pool.pkl --epochs 12 \
      --out runs/g_field.pt
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .field_corrupt import NL, NZ, corrupt_field, ideal_field_from_clean, load_cfg


class FieldDS(Dataset):
    """Ideal field from ground truth as target; corrupted field (or the fused field of a survey) as input."""

    def __init__(self, items, sw_occ_dir: str | None = None, corr_cfg: dict | None = None):
        self.items = items
        self.sw_occ_dir = sw_occ_dir
        self.corr_cfg = corr_cfg

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        clean = ideal_field_from_clean(it["clean"])
        if it.get("mode") == "survey" and it.get("map") and self.sw_occ_dir:
            from .bev import survey_field
            noisy = survey_field(it["map"])
        else:
            rng = np.random.default_rng((torch.initial_seed() + i) % (2 ** 31))
            noisy = corrupt_field(clean, rng, severity=float(it.get("severity", 1.0)), cfg=self.corr_cfg)
        return {"x": torch.from_numpy(noisy), "y": torch.from_numpy(clean)}   # (NZ,H,W), depth bins as channels


def loss_fn(logit, y):
    """BCE + soft Dice, all voxels weighted equally."""
    bce = F.binary_cross_entropy_with_logits(logit, y)
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * y).sum() + 1.0) / (p.sum() + y.sum() + 1.0)
    return bce + dice, {"bce": float(bce), "dice": float(dice)}


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    tot = n = 0.0
    inter = sp = sg = 0.0
    for b in dl:
        x, y = b["x"].to(device), b["y"].to(device)
        o = model(x)
        L, _ = loss_fn(o, y)
        tot += float(L); n += 1
        p = (torch.sigmoid(o) > 0.5).float()
        inter += float((p * y).sum()); sp += float(p.sum()); sg += float(y.sum())
    return tot / max(n, 1), 2 * inter / max(sp + sg, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pools", default="runs/refiner/reconstructor/pool.pkl")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sw-occ-dir", default="runs/sw/reconstructor/train/occ")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--corr-cfg", default="", help="backbone-specific field corruption cfg JSON (from field_calibrate --tune)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from monai.networks.nets import BasicUNet
    model = BasicUNet(spatial_dims=2, in_channels=NZ, out_channels=NZ,
                      features=(32, 64, 128, 256, 512, 32)).to(device)
    print(f"[field] {sum(p.numel() for p in model.parameters())/1e6:.2f}M "
          f"in={NZ} out={NZ} {device}", flush=True)

    P = pickle.load(open(a.pools, "rb"))
    train, val = P["train"], P["val"]
    if a.limit:
        train, val = train[:a.limit], val[:max(2, a.limit // 10)]
    if a.smoke:
        ds = FieldDS(train[:2], a.sw_occ_dir, load_cfg(a.corr_cfg))
        b = {k: v[None].to(device) for k, v in ds[0].items()}
        o = model(b["x"]); L, parts = loss_fn(o, b["y"]); L.backward()
        gn = float(sum(p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5)
        print(f"[smoke] x={tuple(b['x'].shape)} out={tuple(o.shape)} loss={float(L):.4f} "
              f"{parts} grad={gn:.3f} finite={np.isfinite(float(L))}")
        return

    _cfg = load_cfg(a.corr_cfg)
    if _cfg:
        print(f"[field] corruption cfg: {a.corr_cfg} ({len(_cfg)} overrides)", flush=True)
    dtr = DataLoader(FieldDS(train, a.sw_occ_dir, _cfg), batch_size=a.batch_size, shuffle=True,
                     num_workers=a.workers, pin_memory=True, drop_last=True)
    dva = DataLoader(FieldDS(val, a.sw_occ_dir, _cfg), batch_size=a.batch_size, num_workers=2)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    best = -1.0
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = n = 0.0
        for b in dtr:
            x, y = b["x"].to(device, non_blocking=True), b["y"].to(device, non_blocking=True)
            L, _ = loss_fn(model(x), y)
            opt.zero_grad(); L.backward(); opt.step()
            tot += float(L); n += 1
        vl, vd = evaluate(model, dva, device)
        print(f"[ep {ep:3d}] train={tot/max(n,1):.4f} | val={vl:.4f} dice={vd:.4f} "
              f"{time.time()-t0:.0f}s", flush=True)
        if vd > best:
            best = vd; torch.save(model.state_dict(), a.out); print("  *saved", flush=True)
    print(f"FIELD_DONE best_dice={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
