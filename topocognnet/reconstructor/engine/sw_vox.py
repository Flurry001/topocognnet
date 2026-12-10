"""Sliding-window fusion for the voxel and 2D baselines, using the same windows and Hann weights as stitch_fields.
cscan models see the raw 16x16x501 window resized to (48,64,64); bscan models run one B-scan per row.
Writes <out>/<map>_<name>_swocc.npz with occ as fp16 (48, N, N), read by map_battery.

Usage:
    python -m topocognnet.reconstructor.engine.sw_vox --map data/maps/map_env2_045 \
        --ckpt <ckpt.pt> --name unet3d --out <dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .stitch_fields import _GATE_S, MapAScans, N_ANT, hann2d

T_CROP = 656
VOX_PER_ANT = 4                       # 2 cm antenna step / 5 mm voxels


def _load_model(ckpt_path: str, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ck["arch"]
    mode = ck.get("input") or ("bscan" if arch in ("dmrf2d", "unet2d") else "bpa")
    if arch == "dmrf2d":
        from topocognnet.baselines.dmrf_unet.model import DMRFUNet2D
        m = DMRFUNet2D()
    elif arch == "unet2d":
        from monai.networks.nets import BasicUNet

        class _U2(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = BasicUNet(spatial_dims=2, in_channels=1, out_channels=1,
                                     features=(32, 64, 128, 256, 512, 32))

            def forward(self, x):
                return F.interpolate(self.net(x), size=(48, 64),
                                     mode="bilinear", align_corners=False)
        m = _U2()
    else:
        from topocognnet.baselines.vox_zoo.models import build
        m = build(arch)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), arch, mode


@torch.no_grad()
def _win_occ(m, arch, mode, win: np.ndarray, device) -> np.ndarray:
    """Window (16,16,T_raw) to occupancy probability (48,64,64), preprocessed as in training."""
    a = win[0][:, :, _GATE_S:T_CROP]                    # drop batch dim -> (16,16,501)
    t = torch.from_numpy(np.ascontiguousarray(a)).float().to(device)
    if mode == "cscan":
        t = t / t.abs().max().clamp_min(1e-6)
        x = F.interpolate(t.permute(2, 0, 1)[None, None], size=(48, 64, 64),
                          mode="trilinear", align_corners=False)
        from topocognnet.baselines.vox_zoo.models import PAD64, crop48, pad64
        logit = m(pad64(x)) if arch in PAD64 else m(x)
        if arch in PAD64:
            logit = crop48(logit)
        return torch.sigmoid(logit)[0, 0].cpu().numpy()
    # bscan: one B-scan per row
    t = t / t.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    rows = F.interpolate(t.permute(0, 2, 1)[:, None], size=(128, 128),
                         mode="bilinear", align_corners=False)
    sl = torch.sigmoid(m(rows)).reshape(16, 48, 64)
    v = F.interpolate(sl.permute(1, 0, 2)[None, None], size=(48, 64, 64),
                      mode="trilinear", align_corners=True)
    return v[0, 0].cpu().numpy()


def fuse_vox(map_dir: Path, m, arch, mode, device, stride_ant: int = 8):
    ma = MapAScans(map_dir)
    N = ma.grid * N_ANT
    NV = N * VOX_PER_ANT
    vol = np.zeros((48, NV, NV), np.float32)
    wacc = np.zeros((NV, NV), np.float32)
    w2d = hann2d(64)
    for gy in range(0, N - N_ANT + 1, stride_ant):
        for gx in range(0, N - N_ANT + 1, stride_ant):
            win = ma.window(gy, gx)
            if win is None:
                continue
            occ = _win_occ(m, arch, mode, win, device)
            vy, vx = gy * VOX_PER_ANT, gx * VOX_PER_ANT
            vol[:, vy:vy + 64, vx:vx + 64] += occ * w2d
            wacc[vy:vy + 64, vx:vx + 64] += w2d
    vol /= np.maximum(wacc, 1e-6)[None]
    return vol


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    m, arch, mode = _load_model(args.ckpt, device)
    vol = fuse_vox(args.map, m, arch, mode, device, args.stride)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f"{args.map.name}_{args.name}_swocc.npz",
                        occ=vol.astype(np.float16))
    print(f"[sw_vox] {args.map.name} {args.name} ({arch}/{mode}) -> "
          f"occ {vol.shape}", flush=True)


if __name__ == "__main__":
    main()
