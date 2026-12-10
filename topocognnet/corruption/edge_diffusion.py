"""Conditional 1D diffusion model of the Patch Reconstructor's per-pipe geometric error.

Generates the Frenet-frame centerline displacement and radius error of a clean pipe from GT-only
conditioning along arc length; a 1D-conv visibility head predicts where the pipe breaks.
Part of the Corruption Injector; trained on the pipe_dev.npz written by align_pred.py.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_PTS = 24
D_TGT = 4          # (disp_tangent, disp_normal, disp_binormal, dradius)
D_COND = 5         # (depth, gt_radius, occlusion, density, curvature)
T_STEPS = 100


# fill invisible points by interpolation so the diffusion target x0 stays smooth
def _impute(disp, dr, vis):
    P, N = vis.shape
    tgt = np.concatenate([disp, dr[..., None]], axis=-1).astype(np.float32)   # [P,N,4]
    xs = np.arange(N)
    for p in range(P):
        m = vis[p] > 0.5
        if m.sum() == 0:
            tgt[p] = 0.0
        elif m.sum() < N:
            for c in range(D_TGT):
                tgt[p, ~m, c] = np.interp(xs[~m], xs[m], tgt[p, m, c])
    return tgt


def _sinusoidal(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class ResBlock1D(nn.Module):
    def __init__(self, ch, temb):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, 5, padding=2)
        self.c2 = nn.Conv1d(ch, ch, 5, padding=2)
        self.n1 = nn.GroupNorm(8, ch); self.n2 = nn.GroupNorm(8, ch)
        self.temb = nn.Linear(temb, ch)

    def forward(self, x, t):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.temb(t)[:, :, None]
        h = self.c2(F.silu(self.n2(h)))
        return x + h


class EdgeDiffusion(nn.Module):
    """epsilon predictor: (x_t[4], cond[5], t) -> eps[4] over N arc-length points."""
    def __init__(self, hid=96, temb=128, blocks=6):
        super().__init__()
        self.temb = nn.Sequential(nn.Linear(temb, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.inp = nn.Conv1d(D_TGT + D_COND, hid, 5, padding=2)
        self.blocks = nn.ModuleList([ResBlock1D(hid, temb) for _ in range(blocks)])
        self.out = nn.Conv1d(hid, D_TGT, 1)
        self.temb_dim = temb

    def forward(self, x, cond, t):
        te = self.temb(_sinusoidal(t, self.temb_dim))
        h = self.inp(torch.cat([x, cond], dim=1))
        for b in self.blocks:
            h = b(h, te)
        return self.out(F.silu(h))


class VisibilityHead(nn.Module):
    def __init__(self, hid=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(D_COND, hid, 5, padding=2), nn.SiLU(),
            nn.Conv1d(hid, hid, 5, padding=2), nn.SiLU(),
            nn.Conv1d(hid, 1, 1))

    def forward(self, cond):
        return self.net(cond).squeeze(1)     # [B,N] logit


def _betas(T):
    return torch.linspace(1e-4, 0.02, T)


def train(npz, out, epochs=120, bs=256, lr=2e-3, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(npz, allow_pickle=True)
    cond = d["cond"].astype(np.float32)                     # [P,N,5]
    tgt = _impute(d["disp_frenet"], d["dradius"], d["visible"])   # [P,N,4]
    vis = d["visible"].astype(np.float32)                   # [P,N]
    c_mean, c_std = cond.mean((0, 1)), cond.std((0, 1)) + 1e-6
    t_mean, t_std = tgt.mean((0, 1)), tgt.std((0, 1)) + 1e-6
    cond = (cond - c_mean) / c_std; tgt = (tgt - t_mean) / t_std
    C = torch.tensor(cond).permute(0, 2, 1)                 # [P,5,N]
    X = torch.tensor(tgt).permute(0, 2, 1)                  # [P,4,N]
    V = torch.tensor(vis)                                   # [P,N]
    P = C.shape[0]

    betas = _betas(T_STEPS).to(device); alphas = 1 - betas
    abar = torch.cumprod(alphas, 0)
    model = EdgeDiffusion().to(device); vhead = VisibilityHead().to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(vhead.parameters()), lr=lr)
    for ep in range(epochs):
        perm = torch.randperm(P)
        tot = vtot = 0.0
        for i in range(0, P, bs):
            idx = perm[i:i + bs]
            x0 = X[idx].to(device); c = C[idx].to(device); v = V[idx].to(device)
            t = torch.randint(0, T_STEPS, (x0.shape[0],), device=device)
            noise = torch.randn_like(x0)
            ab = abar[t][:, None, None]
            xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
            eps = model(xt, c, t)
            loss = F.mse_loss(eps, noise)
            vlogit = vhead(c); vloss = F.binary_cross_entropy_with_logits(vlogit, v)
            opt.zero_grad(); (loss + vloss).backward(); opt.step()
            tot += loss.item() * len(idx); vtot += vloss.item() * len(idx)
        if ep % 20 == 0 or ep == epochs - 1:
            print(f"  ep{ep:3d}  eps_mse={tot/P:.4f}  vis_bce={vtot/P:.4f}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t_medabs = np.median(np.abs(tgt), axis=(0, 1))    # robust per-channel scale, standardized space
    torch.save({"model": model.state_dict(), "vhead": vhead.state_dict(),
                "c_mean": c_mean, "c_std": c_std, "t_mean": t_mean, "t_std": t_std,
                "t_medabs": t_medabs, "T": T_STEPS}, out)
    print(f"  -> {out}")
    return model, vhead, (c_mean, c_std, t_mean, t_std)


_CACHE: dict = {}


@torch.no_grad()
def sample(ckpt, cond_np, device=None, seed=0, with_vis_p=False):
    """cond_np: [B,N,5] GT conditioning. Returns (disp_frenet[B,N,3], dradius[B,N], vis[B,N]).

    with_vis_p=True also returns vis_p[B,N] = P(visible).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (str(ckpt), device)
    if key not in _CACHE:
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model = EdgeDiffusion().to(device); model.load_state_dict(ck["model"]); model.eval()
        vhead = VisibilityHead().to(device); vhead.load_state_dict(ck["vhead"]); vhead.eval()
        _CACHE[key] = (model, vhead, ck)
    model, vhead, ck = _CACHE[key]
    g = torch.Generator(device=device).manual_seed(seed)
    c = (cond_np - ck["c_mean"]) / ck["c_std"]
    C = torch.tensor(c, dtype=torch.float32, device=device).permute(0, 2, 1)
    B = C.shape[0]
    betas = _betas(ck["T"]).to(device); alphas = 1 - betas; abar = torch.cumprod(alphas, 0)
    x = torch.randn(B, D_TGT, N_PTS, device=device, generator=g)
    for t in reversed(range(ck["T"])):
        tt = torch.full((B,), t, device=device, dtype=torch.long)
        eps = model(x, C, tt)
        a = alphas[t]; ab = abar[t]
        mean = (x - (1 - a) / (1 - ab).sqrt() * eps) / a.sqrt()
        x = mean if t == 0 else mean + betas[t].sqrt() * torch.randn(x.shape, device=device, generator=g)
    xs = x.cpu().numpy()                                                  # standardized [B,4,N]
    # The deviation is heavy-tailed, so rescale samples to the training median magnitude
    # per channel instead of trusting the std.
    if B >= 64 and "t_medabs" in ck:
        samp = np.median(np.abs(xs), axis=(0, 2), keepdims=True) + 1e-6
        xs = xs * (np.asarray(ck["t_medabs"], np.float32).reshape(1, D_TGT, 1) / samp)
    tgt = np.transpose(xs, (0, 2, 1)) * ck["t_std"] + ck["t_mean"]        # denorm [B,N,4]
    vis_p = torch.sigmoid(vhead(C)).cpu().numpy()                         # [B,N] P(visible)
    # Threshold a smooth Gaussian field so breaks are contiguous gaps rather than scattered
    # points; the marginal break rate 1 - vis_p is preserved.
    from scipy.special import ndtri
    rng = np.random.default_rng(seed + 7)
    white = rng.standard_normal(vis_p.shape)
    kern = np.exp(-0.5 * (np.arange(-4, 5) / 2.0) ** 2); kern /= kern.sum()
    g = np.stack([np.convolve(white[b], kern, mode="same") for b in range(B)])
    g /= (g.std(axis=1, keepdims=True) + 1e-9)
    thr = ndtri(np.clip(1.0 - vis_p, 1e-3, 1 - 1e-3))
    vis = (g >= thr).astype(np.float32)
    if with_vis_p:
        return tgt[..., :3], tgt[..., 3], vis, vis_p.astype(np.float32)
    return tgt[..., :3], tgt[..., 3], vis


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", default="runs/corruption/pipe_dev.npz")
    ap.add_argument("--out", default="runs/corruption/edge_diffusion.pt")
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()
    train(args.npz, args.out, epochs=args.epochs)


if __name__ == "__main__":
    main()
