"""Render survey-level panels (ground truth, BPA, stitched patches, sliding window, Graph Refiner)
as separate PNGs with a fixed camera, fixed axis ranges and one shared crop.

  python figures/render_map_panels.py --config figures/map_panels.json
"""
from __future__ import annotations
import argparse, io, json, os, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--size", type=int, default=900)
ap.add_argument("--zex", type=float, default=0.30, help="depth exaggeration (scene aspectratio z)")
ap.add_argument("--eye", nargs=3, type=float, default=[1.05, -1.45, 0.95])
ap.add_argument("--rscale", type=float, default=2.0)
a = ap.parse_args()
CFG = json.load(open(a.config))
MAPM = float(CFG.get("map_m", 4.0))
WANT = CFG.get("panels") or ["gt", "bpa", "stitch", "sw", "fin"]
os.environ["TCN_MAP_M"] = str(MAPM)
sys.path.insert(0, os.getcwd())

import plotly.graph_objects as go
from PIL import Image, ImageChops
from topocognnet.refiner.viz import _tube_mesh
from topocognnet.reconstructor.engine.map_battery import _core_gt

COL = {"gt": "#22d3ee", "bpa": "#3b7dbd", "stitch": "#a78bfa", "sw": "#60a5fa", "fin": "#2563eb"}


class _F:
    def __init__(self): self.fig = go.Figure()
    def add_trace(self, t, *_): self.fig.add_trace(t)


def clip_edges(edges):
    out = []
    for e in edges:
        pl = e.get("polyline") or []
        if len(pl) < 2: continue
        if not any(0 <= q[1] <= MAPM and 0 <= q[2] <= MAPM for q in pl): continue
        e = dict(e)
        e["polyline"] = [[q[0], min(max(q[1], 0.0), MAPM), min(max(q[2], 0.0), MAPM)] for q in pl]
        out.append(e)
    return out


def shoot(fig):
    fig.update_layout(width=a.size, height=a.size, margin=dict(l=0, r=0, t=0, b=0),
                      showlegend=False, paper_bgcolor="white",
                      scene=dict(aspectmode="manual", aspectratio=dict(x=1, y=1, z=a.zex),
                                 bgcolor="white",
                                 camera=dict(eye=dict(x=a.eye[0], y=a.eye[1], z=a.eye[2]),
                                             up=dict(x=0, y=0, z=1)),
                                 xaxis=dict(range=[0, MAPM], title="", showticklabels=False,
                                            showbackground=True, backgroundcolor="#f5f7fb",
                                            gridcolor="#dde3ec", zeroline=False),
                                 yaxis=dict(range=[0, MAPM], title="", showticklabels=False,
                                            showbackground=True, backgroundcolor="#f5f7fb",
                                            gridcolor="#dde3ec", zeroline=False),
                                 zaxis=dict(range=[0.24, 0], title="", showticklabels=False,
                                            showbackground=True, backgroundcolor="#eceff5",
                                            gridcolor="#dde3ec", zeroline=False)))
    return Image.open(io.BytesIO(fig.to_image(format="png", scale=1))).convert("RGB")


def tube(edges, col):
    f = _F()
    _tube_mesh(f, 1, edges, lambda e: e["polyline"],
               lambda e: e.get("radius_profile") or [0.02], col, a.rscale)
    return shoot(f.fig)


def bpa_cloud(path, col):
    vol = np.load(path)["vol"].astype(np.float32)
    n = int(round(MAPM / 0.005)); vol = vol[:, :n, :n]
    vv = vol[:, ::2, ::2]
    zi, yi, xi = np.nonzero(vv > 0.30)
    if len(zi) > 250000:
        s = np.random.RandomState(0).choice(len(zi), 250000, replace=False)
        zi, yi, xi = zi[s], yi[s], xi[s]
    f = go.Figure(go.Scatter3d(x=xi * 0.01, y=yi * 0.01, z=zi * 0.005, mode="markers",
                               marker=dict(size=1.7, color=col, opacity=0.85, line=dict(width=0)),
                               hoverinfo="skip"))
    return shoot(f)


def bbox_of(im):
    return ImageChops.difference(im, Image.new(im.mode, im.size, (255, 255, 255))).getbbox()


out = Path(CFG["out"]); out.mkdir(parents=True, exist_ok=True)
cells = {}
for sname, cfg in CFG["sets"].items():
    for M in cfg["maps"]:
        for p in WANT:
            if p == "gt":
                g = json.load(open(f"data/maps/{M}/gt_graph.json"))
                _, ed = _core_gt(g["nodes"], [e for e in g["edges"]
                                              if str(e.get("exists", "True")) != "False"])
                im = tube(ed, COL["gt"])
            elif p == "bpa":
                im = bpa_cloud(f"{cfg['bpa']}/{M}_bpa_map.npz", COL["bpa"])
            else:
                suf = "_swgraph" if p == "fin" else "_skelgraph"
                im = tube(clip_edges(json.load(open(f"{cfg[p]}/{M}{suf}.json"))["edges"]), COL[p])
            cells[(M, p)] = im
            print(M, p, flush=True)

bbs = [b for b in (bbox_of(i) for i in cells.values()) if b]
pad = 8
x0 = max(0, min(b[0] for b in bbs) - pad); y0 = max(0, min(b[1] for b in bbs) - pad)
x1 = min(a.size, max(b[2] for b in bbs) + pad); y1 = min(a.size, max(b[3] for b in bbs) + pad)
for (M, p), im in cells.items():
    im.crop((x0, y0, x1, y1)).save(out / f"{M}_{p}.png")
print("saved", out)
