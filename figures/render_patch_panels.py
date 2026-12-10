"""Render patch-level comparison panels: rows = methods, columns = test patches.

Graph models (Patch Reconstructor, PR-Inv) are drawn as tubes from radius_profile; voxel models
are drawn as occupancy surfaces (marching cubes), since they have no topology.

  python figures/render_patch_panels.py \
      --patches <dir> ... --out runs/figures/patch_panels
  # without --patches, --pick chooses test patches from --splits (preferring junctions)
"""
from __future__ import annotations
import argparse, io, json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.getcwd())
import torch
import plotly.graph_objects as go
from PIL import Image, ImageChops

from topocognnet.reconstructor.data.rasterize import Schema
from topocognnet.reconstructor.data.scene_schema import Volume
from topocognnet.reconstructor.data.dataset import load_ascan
from topocognnet.reconstructor.models.multitask_unet import MultiTaskUNet, MultiTaskUNetConfig
from topocognnet.reconstructor.engine.visualize_graph import (ExtractConfig, _bpa_zyx, _edge_polyline,
                                                   _gt_graph, _node_pos, predict_scene)
from topocognnet.refiner.viz import _tube_mesh

VOX = 0.005
CORE = (0.24, 0.32, 0.32)                      # (z,y,x) in meters
COL_GT, COL_PRED = "#22d3ee", "#60a5fa"
CAM = dict(eye=dict(x=1.15, y=-1.55, z=1.25), up=dict(x=0, y=0, z=1))

# (row name, kind, checkpoint, input); row names also name the panel files
ROWS = [
    ("Ground truth",        "gt",   "",                                              ""),
    ("BPA (no learning)",   "bpa",  "",                                              ""),
    ("Patch Reconstructor (ours)", "graph", "checkpoints/reconstructor/patch_reconstructor.pt",        ""),
    ("PR-Inv (ours)",  "graph", "checkpoints/reconstructor/pr_inv_without_soilrand.pt", "cscan"),
    ("TransUNet3D",         "vox",  "checkpoints/baselines/transunet3d_cscan.pt", ""),
    ("UNet3D",              "vox",  "checkpoints/baselines/unet3d_cscan.pt",      ""),
    ("3DInvNet",            "inv",  "checkpoints/baselines/3dinvnet_bpa.pt",      ""),
    ("SwinUNETR",           "vox",  "checkpoints/baselines/swinunetr_cscan.pt",   ""),
    ("UNet2D",              "vox",  "checkpoints/baselines/unet2d_bscan.pt",      ""),
    ("DMRF-UNet",           "vox",  "checkpoints/baselines/dmrf2d_bscan.pt",      ""),
]


class _F:
    def __init__(self): self.fig = go.Figure()
    def add_trace(self, t, *_): self.fig.add_trace(t)


def bbox_of(im):
    bg = Image.new(im.mode, im.size, (255, 255, 255))
    return ImageChops.difference(im, bg).getbbox()


def union_crop(ims, pad=6):
    """One crop for all panels; per-panel crops would change the scale and pipe thickness."""
    bbs = [b for b in (bbox_of(i) for i in ims) if b]
    if not bbs: return ims
    x0 = max(0, min(b[0] for b in bbs) - pad); y0 = max(0, min(b[1] for b in bbs) - pad)
    x1 = min(ims[0].width, max(b[2] for b in bbs) + pad)
    y1 = min(ims[0].height, max(b[3] for b in bbs) + pad)
    return [i.crop((x0, y0, x1, y1)) for i in ims]


def _layout(fig, size):
    fig.update_layout(width=size, height=size, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      paper_bgcolor="white",
                      scene=dict(aspectmode="data", camera=CAM, bgcolor="white",
                                 xaxis=dict(range=[0, CORE[2]], showticklabels=False, title="",
                                            showbackground=True, backgroundcolor="#f4f6fa",
                                            gridcolor="#dfe4ec", zeroline=False),
                                 yaxis=dict(range=[0, CORE[1]], showticklabels=False, title="",
                                            showbackground=True, backgroundcolor="#f4f6fa",
                                            gridcolor="#dfe4ec", zeroline=False),
                                 zaxis=dict(range=[CORE[0], 0], showticklabels=False, title="",
                                            showbackground=True, backgroundcolor="#eef1f6",
                                            gridcolor="#dfe4ec", zeroline=False)))
    return Image.open(io.BytesIO(fig.to_image(format="png", scale=1))).convert("RGB")


def tube_panel(edges, get_poly, get_rad, col, size, rscale=1.0):
    f = _F(); _tube_mesh(f, 1, edges, get_poly, get_rad, col, rscale)
    return _layout(f.fig, size)


def vox_panel(mask, col, size):
    """Marching-cubes surface of an occupancy mask (48,64,64) in (z,y,x)."""
    f = go.Figure()
    if mask.sum() > 0:
        from skimage.measure import marching_cubes
        from scipy.ndimage import gaussian_filter
        v = gaussian_filter(mask.astype(np.float32), 0.7)
        try:
            verts, faces, _, _ = marching_cubes(v, 0.4, spacing=(VOX, VOX, VOX))
            f.add_trace(go.Mesh3d(x=verts[:, 2], y=verts[:, 1], z=verts[:, 0],
                                  i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                                  color=col, opacity=1.0, flatshading=True, showscale=False,
                                  lighting=dict(ambient=0.55, diffuse=0.8, specular=0.2)))
        except (RuntimeError, ValueError):
            pass
    return _layout(f, size)


def pick_patches(splits, n):
    """Prefer patches with 3-6 existing edges and a junction, half Medium-T and half Heavy-T."""
    test = json.loads(Path(splits).read_text())["test"]
    out = {"env2": [], "env3": []}
    for p in test:
        tier = "env3" if "env3" in p else "env2"
        if len(out[tier]) >= n // 2: continue
        g = Path(p) / "graphs" / "core_observed.graph.json"
        if not g.exists(): continue
        j = json.loads(g.read_text())
        ed = [e for e in j["edges"] if str(e.get("exists", "True")) != "False"]
        deg = {}
        for e in ed:
            deg[e["u"]] = deg.get(e["u"], 0) + 1; deg[e["v"]] = deg.get(e["v"], 0) + 1
        if 3 <= len(ed) <= 6 and max(deg.values(), default=0) >= 3:
            out[tier].append(p)
        if len(out["env2"]) >= n // 2 and len(out["env3"]) >= n // 2: break
    return out["env2"] + out["env3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", nargs="*", default=None)
    ap.add_argument("--splits", default="configs/splits/eval1k.json")
    ap.add_argument("--pick", type=int, default=4)
    ap.add_argument("--size", type=int, default=560)
    ap.add_argument("--t-crop", type=int, default=656)
    ap.add_argument("--bpa-thr", type=float, default=0.30)
    ap.add_argument("--out", default="runs/figures/patch_panels")
    a = ap.parse_args()

    pats = a.patches or pick_patches(a.splits, a.pick)
    print("patches:", *pats, sep="\n  ", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "patches.json").write_text(json.dumps(pats, indent=1))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    schema = Schema.load(Path("topocognnet/reconstructor/configs/schema.yaml"))
    V = Volume(shape=[48, 64, 64], spacing=[VOX] * 3, origin=[0.0] * 3)
    ecfg = ExtractConfig()

    from topocognnet.baselines.vox_zoo.models import PAD64, build as vbuild, crop48, pad64

    loaded = {}
    for name, kind, ck_path, mode in ROWS:
        if kind == "graph":
            ck = torch.load(ck_path, map_location=dev, weights_only=False)
            m = MultiTaskUNet(MultiTaskUNetConfig(**ck["cfg"]["model"])).to(dev).eval()
            m.load_state_dict(ck["model"]); loaded[name] = (m, mode)
        elif kind == "inv":
            from topocognnet.baselines.invnet3d.model import InvNet3D
            m = InvNet3D().to(dev).eval()
            sd = torch.load(ck_path, map_location=dev, weights_only=False)
            m.load_state_dict(sd["model"] if "model" in sd else sd); loaded[name] = (m, "bpa")
        elif kind == "vox":
            ck = torch.load(ck_path, map_location=dev, weights_only=False)
            arch = ck["arch"]
            vmode = ck.get("input") or ("bscan" if arch in ("dmrf2d", "unet2d") else "bpa")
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
                        return torch.nn.functional.interpolate(self.net(x), size=(48, 64),
                                                               mode="bilinear", align_corners=False)
                m = _U2()
            else:
                m = vbuild(arch)
            m.load_state_dict(ck["model"]); m.to(dev).eval()
            loaded[name] = (m, (arch, vmode))
        print("loaded", name, flush=True)

    F = torch.nn.functional

    def vox_occ(m, arch, mode, d, ascan, bpa):
        with torch.no_grad():
            if mode == "bpa":
                x = torch.from_numpy(bpa.astype(np.float32))[None, None].to(dev)
            elif mode == "cscan":
                t = torch.from_numpy(np.ascontiguousarray(ascan[0])).float()
                t = t / t.abs().max().clamp_min(1e-6)
                x = F.interpolate(t.permute(2, 0, 1)[None, None].to(dev), size=(48, 64, 64),
                                  mode="trilinear", align_corners=False)
            else:
                t = torch.from_numpy(np.ascontiguousarray(ascan[0])).float()
                t = t / t.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                t = F.interpolate(t.permute(0, 2, 1)[:, None].to(dev), size=(128, 128),
                                  mode="bilinear", align_corners=False)
                sl = torch.sigmoid(m(t)).reshape(16, 48, 64)
                v = F.interpolate(sl.permute(1, 0, 2)[None, None], size=(48, 64, 64),
                                  mode="trilinear", align_corners=True)[0, 0]
                return (v > 0.5).cpu().numpy()
            logit = m(pad64(x)) if arch in PAD64 else m(x)
            if arch in PAD64: logit = crop48(logit)
            return (torch.sigmoid(logit)[0, 0] > 0.5).cpu().numpy()

    cells = {}
    for ci, p in enumerate(pats):
        d = Path(p)
        ascan = load_ascan(d / "physics" / "scan.h5", a.t_crop)
        bpa = _bpa_zyx(d)
        cscan = None
        for name, kind, _ck, mode in ROWS:
            if kind == "gt":
                nodes, edges = _gt_graph(d)
                npos = {n["id"]: _node_pos(n) for n in nodes}
                ed = [e for e in edges if str(e.get("exists", "True")) != "False"]
                im = tube_panel(ed, lambda e: _edge_polyline(e, npos),
                                lambda e: e.get("radius_profile") or [0.02], COL_GT, a.size)
            elif kind == "bpa":
                b = bpa.copy(); b[:6] = 0.0
                im = vox_panel(b / max(float(b.max()), 1e-9) > a.bpa_thr, COL_PRED, a.size)
            elif kind == "graph":
                m, md = loaded[name]
                feed = bpa[None] if md == "bpa" else None
                if md == "cscan":
                    if cscan is None:
                        t = torch.from_numpy(np.ascontiguousarray(ascan[0])).float()
                        t = t / t.abs().max().clamp_min(1e-6)
                        cscan = F.interpolate(t.permute(2, 0, 1)[None, None], size=(48, 64, 64),
                                              mode="trilinear", align_corners=False)[0].numpy()
                    feed = cscan
                sc = predict_scene(m, ascan, V, schema, dev, bpa=feed, cfg=ecfg, return_dense=False)
                pos = {n.id: tuple(n.coord) for n in sc.graph.nodes}
                im = tube_panel(sc.graph.edges, lambda e: _edge_polyline(e, pos),
                                lambda e: e.attrs.get("radius_profile") or [0.02], COL_PRED, a.size)
            else:
                m, info = loaded[name]
                arch, vmode = ("invnet3d", "bpa") if kind == "inv" else info
                if kind == "inv":
                    with torch.no_grad():     # 3DInvNet already outputs probabilities
                        x = torch.from_numpy(bpa.astype(np.float32))[None, None].to(dev)
                        occ = (m(x)[0, 0] > 0.5).cpu().numpy()
                else:
                    occ = vox_occ(m, arch, vmode, d, ascan, bpa)
                im = vox_panel(occ, COL_PRED, a.size)
            cells[(name, ci)] = im
            print(f"  {d.name}  {name}", flush=True)

    keys = list(cells)
    crops = union_crop([cells[k] for k in keys])
    for k, im in zip(keys, crops):
        name, ci = k
        im.save(out / f"c{ci}_{name.replace(' ', '_').replace('(', '').replace(')', '')}.png")
    print("saved", out)


if __name__ == "__main__":
    main()
