"""3D HTML views of Patch Reconstructor predictions on patches: GT graph, predicted graph (edges colored
by strand) and their overlay. Optional panels: P(pipe)/P(structure) isosurfaces (--dense), classic BPA (--bpa),
3DInvNet (--invnet), and unlabeled GT pipes in the halo around the core (--halo-margin).

Usage:
    python -m topocognnet.reconstructor.engine.visualize_graph \
        --ckpt <ckpt.pt> --splits <splits.json> --t-crop 656 \
        --n 12 --dense --halo-margin 0.08 --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from scipy.spatial import cKDTree

from ..data.dataset import load_ascan
from ..data.rasterize import Schema
from ..data.scene_schema import Volume
from ..graph.extract import ExtractConfig, extract_graph
from ..models.heads import activate
from ..models.multitask_unet import MultiTaskUNet, MultiTaskUNetConfig

# node type -> (color, marker); boundary nodes mark where a pipe leaves the patch
NODE_STYLE = {
    "endpoint":       ("#48bb78", "circle"),
    "branch":         ("#f6ad55", "diamond"),
    "junction":       ("#f6ad55", "diamond"),
    "structure_port": ("#9f7aea", "square"),
    "boundary":       ("#e53e3e", "diamond-open"),
}
STRAND_PALETTE = ["#3182ce", "#dd6b20", "#38a169", "#d53f8c", "#805ad5",
                  "#319795", "#d69e2e", "#e53e3e", "#00b5d8", "#718096"]


def _norm_kind(k: str) -> str:
    return (k or "").lower()


def _node_pos(n: dict):
    p = n.get("pos") or n.get("coord")
    return float(p[0]), float(p[1]), float(p[2])     # z, y, x


def _gt_graph(sample_dir: Path):
    """Read the GT graph (core_observed first). Returns (nodes, edges)."""
    for fn in ("core_observed.graph.json", "full_clean.graph.json"):
        f = sample_dir / "graphs" / fn
        if f.exists():
            g = json.loads(f.read_text())
            return g["nodes"], g["edges"]
    return [], []


CORE_XY = 0.32                     # core width (m)
CORE_Z = 0.24                      # core depth (m)


def _polys_from_edges(edges, node_pos) -> list[np.ndarray]:
    """Edges -> list of [N,3] (z,y,x) polylines."""
    out = []
    for e in edges:
        poly = _edge_polyline(e, node_pos)
        if len(poly) >= 2:
            out.append(np.asarray(poly, dtype=np.float64))
    return out


def _halo_polys(sample_dir: Path, margin: float) -> list[np.ndarray]:
    """Pipe segments of the full_clean graph outside the core but within core +- margin.

    Halo pipes produce echoes but are not in labels.npz, which only covers the core."""
    f = sample_dir / "graphs" / "full_clean.graph.json"
    if not f.exists():
        return []
    g = json.loads(f.read_text())
    npos = {n["id"]: _node_pos(n) for n in g["nodes"]}
    lo, hi = -margin, CORE_XY + margin
    segs, cur = [], []
    for p in _polys_from_edges(g["edges"], npos):
        # resample to 5 mm and keep the points in the halo band
        p = _resample(p, 0.005)
        for pt in p:
            in_band = (lo <= pt[1] <= hi) and (lo <= pt[2] <= hi)
            in_core = (0.0 <= pt[1] <= CORE_XY) and (0.0 <= pt[2] <= CORE_XY)
            if in_band and not in_core:
                cur.append(pt)
            elif cur:
                if len(cur) >= 2:
                    segs.append(np.asarray(cur))
                cur = []
        if len(cur) >= 2:
            segs.append(np.asarray(cur))
        cur = []
    return segs


def _resample(poly: np.ndarray, step: float = 0.005) -> np.ndarray:
    """Resample a polyline at a fixed arc-length step."""
    p = np.asarray(poly, dtype=np.float64)
    if len(p) < 2:
        return p
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] < 1e-9:
        return p[:1]
    t = np.arange(0.0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], axis=1)


def _pts(polys: list[np.ndarray], step: float = 0.005) -> np.ndarray:
    if not polys:
        return np.zeros((0, 3))
    return np.concatenate([_resample(p, step) for p in polys], axis=0)


def _in_core(pts: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return pts
    m = ((pts[:, 0] >= 0) & (pts[:, 0] <= CORE_Z) &
         (pts[:, 1] >= 0) & (pts[:, 1] <= CORE_XY) &
         (pts[:, 2] >= 0) & (pts[:, 2] <= CORE_XY))
    return pts[m]


def centerline_pr(pred_polys, gt_polys, tol: float = 0.03) -> dict:
    """Centerline precision/recall within tol, counted inside the core only.

    Preferred over Dice, since imaged blobs are wider than thin pipes at 6 cm resolution."""
    P = _in_core(_pts(pred_polys))
    G = _in_core(_pts(gt_polys))
    if len(P) == 0 or len(G) == 0:
        return {"prec": float("nan") if len(G) else 1.0,
                "rec": 0.0 if len(G) else float("nan"),
                "n_pred": int(len(P)), "n_gt": int(len(G))}
    prec = float((cKDTree(G).query(P)[0] <= tol).mean())
    rec = float((cKDTree(P).query(G)[0] <= tol).mean())
    return {"prec": prec, "rec": rec, "n_pred": int(len(P)), "n_gt": int(len(G))}


ISO_STRIDE = 2          # 1 cm display grid, well below the ~6 cm resolution
_GRID: dict = {}


def _iso_grid(shape, spacing, stride):
    key = (shape, spacing, stride)
    if key not in _GRID:
        D, H, W = shape
        zs = np.arange(0, D, stride) * spacing[0]
        ys = np.arange(0, H, stride) * spacing[1]
        xs = np.arange(0, W, stride) * spacing[2]
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        _GRID[key] = (X.ravel().astype(np.float32), Y.ravel().astype(np.float32),
                      Z.ravel().astype(np.float32))
    return _GRID[key]


def auto_thr(vol: np.ndarray, base: float, *, min_vox: int = 150,
             pct: float = 99.3) -> tuple[float, bool]:
    """Use base if enough voxels exceed it, else a percentile threshold. Returns (thr, fell_back).

    A fixed threshold can draw nothing on a weak field, which would look like an empty prediction."""
    n = int((vol > base).sum())
    if n >= min_vox:
        return float(base), False
    thr = float(np.percentile(vol, pct))
    return (thr if thr < float(vol.max()) else float(vol.max()) * 0.5), True


def _iso(vol: np.ndarray, color: str, thr: float, *, opacity: float = 0.55,
         stride: int = ISO_STRIDE, spacing=(0.005, 0.005, 0.005)) -> go.Isosurface:
    """(z,y,x) volume -> Isosurface in meters (depth points down via the scene axis)."""
    xf, yf, zf = _iso_grid(vol.shape, tuple(spacing), stride)
    v = vol[::stride, ::stride, ::stride].astype(np.float32)
    vmax = float(v.max())
    return go.Isosurface(
        x=xf, y=yf, z=zf, value=v.ravel(),
        isomin=float(thr), isomax=vmax if vmax > thr else thr + 1e-3,
        surface_count=2, colorscale=[[0, color], [1, color]],
        showscale=False, opacity=opacity, showlegend=False,
        caps=dict(x_show=False, y_show=False, z_show=False))


def _line_traces(polys, color: str, width: int = 5, opacity: float = 1.0,
                 dash: str | None = None):
    ts = []
    for s in polys:
        ts.append(go.Scatter3d(
            x=s[:, 2], y=s[:, 1], z=s[:, 0], mode="lines",
            line=dict(color=color, width=width, **({"dash": dash} if dash else {})),
            opacity=opacity, showlegend=False, hoverinfo="skip"))
    return ts


def _draw_nodes(nodes, *, get_pos, get_kind):
    """One Scatter3d trace per node type."""
    traces = []
    by_kind: dict[str, list] = {}
    for n in nodes:
        k = _norm_kind(get_kind(n))
        by_kind.setdefault(k, []).append(get_pos(n))
    for k, pts in by_kind.items():
        color, symbol = NODE_STYLE.get(k, ("#a0aec0", "circle"))
        z, y, x = zip(*pts)
        traces.append(go.Scatter3d(
            x=x, y=y, z=z, mode="markers",
            marker=dict(size=6, color=color, symbol=symbol,
                        line=dict(width=1, color="white")),
            showlegend=False,
        ))
    return traces


def _edge_polyline(e, node_pos):
    poly = e.get("polyline") if isinstance(e, dict) else e.attrs.get("polyline")
    if poly:
        return [(float(p[0]), float(p[1]), float(p[2])) for p in poly]
    u = e["u"] if isinstance(e, dict) else e.u
    v = e["v"] if isinstance(e, dict) else e.v
    if u in node_pos and v in node_pos:
        return [node_pos[u], node_pos[v]]
    return []


def _draw_edges(edges, node_pos, *, strand_color=False, name="edge"):
    traces = []
    for e in edges:
        poly = _edge_polyline(e, node_pos)
        if len(poly) < 2:
            continue
        z, y, x = zip(*poly)
        if strand_color:
            sid = (e.attrs.get("strand_id", -1) if not isinstance(e, dict)
                   else e.get("strand_id", -1))
            col = STRAND_PALETTE[sid % len(STRAND_PALETTE)] if sid is not None and sid >= 0 else "#cbd5e0"
            lbl = f"strand {sid}"
        else:
            col = "#90cdf4"; lbl = name
        traces.append(go.Scatter3d(
            x=x, y=y, z=z, mode="lines",
            line=dict(width=6, color=col), name=lbl, showlegend=False))
    return traces


def _draw_edges_straight(edges, node_pos):
    """Abstract topology view: straight lines between nodes, colored by strand."""
    traces = []
    for e in edges:
        u = e.u if not isinstance(e, dict) else e["u"]
        v = e.v if not isinstance(e, dict) else e["v"]
        if u not in node_pos or v not in node_pos:
            continue
        p0, p1 = node_pos[u], node_pos[v]
        sid = (e.attrs.get("strand_id", -1) if not isinstance(e, dict)
               else e.get("strand_id", -1))
        col = (STRAND_PALETTE[sid % len(STRAND_PALETTE)]
               if sid is not None and sid >= 0 else "#cbd5e0")
        traces.append(go.Scatter3d(
            x=[p0[2], p1[2]], y=[p0[1], p1[1]], z=[p0[0], p1[0]],
            mode="lines", line=dict(width=6, color=col), showlegend=False))
    return traces


def _scene3d(margin: float = 0.0):
    # Fixed ranges so all panels show the same volume; z runs from 0.24 to 0 (surface on top).
    # margin > 0 widens the horizontal range to show halo pipes.
    return dict(
        xaxis=dict(title="X (m)", range=[-margin, CORE_XY + margin], autorange=False,
                   backgroundcolor="#1a1a2e"),
        yaxis=dict(title="Y (m)", range=[-margin, CORE_XY + margin], autorange=False,
                   backgroundcolor="#1a1a2e"),
        zaxis=dict(title="Z depth (m)", range=[CORE_Z, 0], autorange=False,
                   backgroundcolor="#1a1a2e"),
        bgcolor="#1a1a2e", aspectmode="manual",
        aspectratio=dict(x=1, y=1, z=0.75),
        camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)))


@torch.no_grad()
def predict_scene(model, ascan, volume, schema, device, bpa=None,
                  cfg: ExtractConfig | None = None, return_dense: bool = False):
    """A-scan -> scene, plus dense fields {P_pipe, P_struct, L} of shape (48,64,64) if return_dense."""
    x = torch.from_numpy(ascan).unsqueeze(0).float().to(device)
    if getattr(model.cfg, "use_bpa", False) and bpa is not None:
        bt = torch.from_numpy(bpa).unsqueeze(0).float().to(device)
        feat = model.backbone(x, bt)
    else:
        feat = model.backbone(x)
    a = activate(model.heads(feat))
    S = a["S"][0].cpu().numpy(); L = a["L"][0, 0].cpu().numpy()
    R = a["R"][0, 0].cpu().numpy() if "R" in a else None
    T = a["T"][0].cpu().numpy() if "T" in a else None
    J = a["J"][0, 0].cpu().numpy(); Jt = a["Jt"][0].cpu().numpy() if "Jt" in a else None
    M = a["M"][0].cpu().numpy() if "M" in a else None
    E = a["E"][0].cpu().numpy() if "E" in a else None
    scene = extract_graph(S, L, R, T, J, Jt, M, volume=volume, schema=schema,
                          cfg=cfg or ExtractConfig(), feat=feat[0].cpu().numpy(),
                          E_pred=E)
    if not return_dense:
        return scene
    dense = {"P_pipe": S[1], "L": L,
             "P_struct": S[2] if S.shape[0] > 2 else np.zeros_like(L)}
    return scene, dense


def _bpa_zyx(sample_dir: Path) -> np.ndarray:
    """Raw BPA envelope in (z,y,x), cached as fp16 in dense/bpa.npy; 3DInvNet takes this format."""
    cache = sample_dir / "dense" / "bpa.npy"
    if cache.exists():
        return np.load(cache).astype(np.float32)
    from topocognnet.baselines.bpa import load_scan, run_bpa
    vol = run_bpa(load_scan(sample_dir / "physics" / "scan.h5"))   # (x,y,z)
    zyx = np.ascontiguousarray(vol.transpose(2, 1, 0)).astype(np.float16)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, zyx)
    return zyx.astype(np.float32)


def make_html(sample_dir: Path, model, schema, device, out_html: Path, *,
              extract_cfg: ExtractConfig | None = None, dense: bool = False,
              show_bpa: bool = False, halo_margin: float = 0.0,
              tol: float = 0.03, t_crop: int = 0,
              invnet=None, minimal: bool = False,
              model2=None, label: str = "pred", label2: str = "pred2"):
    extract_cfg = extract_cfg or ExtractConfig()
    gt_nodes, gt_edges = _gt_graph(sample_dir)
    gt_pos = {n["id"]: _node_pos(n) for n in gt_nodes}
    gt_polys = _polys_from_edges(gt_edges, gt_pos)
    halo_polys = _halo_polys(sample_dir, halo_margin) if halo_margin > 0 else []

    ascan = load_ascan(sample_dir / "physics" / "scan.h5", t_crop)
    V = Volume(shape=[48, 64, 64], spacing=[0.005, 0.005, 0.005], origin=[0.0, 0.0, 0.0])
    bpa_in = None
    if getattr(model.cfg, "use_bpa", False):
        bp = sample_dir / "dense" / "bpa.npy"
        bpa_in = (np.load(bp).astype(np.float32)[None] if bp.exists()
                  else np.zeros((1, 48, 64, 64), np.float32))
    out = predict_scene(model, ascan, V, schema, device, bpa=bpa_in,
                        cfg=extract_cfg, return_dense=(dense or show_bpa))
    scene, dfields = out if (dense or show_bpa) else (out, None)
    pr_pos = {n.id: tuple(n.coord) for n in scene.graph.nodes}
    pr_polys = _polys_from_edges(scene.graph.edges, pr_pos)
    pr = centerline_pr(pr_polys, gt_polys, tol=tol)

    scene2 = None; pr2 = None
    if model2 is not None:
        scene2 = predict_scene(model2, ascan, V, schema, device, bpa=None,
                               cfg=extract_cfg, return_dense=False)
        pr2_pos = {n.id: tuple(n.coord) for n in scene2.graph.nodes}
        pr2_polys = _polys_from_edges(scene2.graph.edges, pr2_pos)
        pr2 = centerline_pr(pr2_polys, gt_polys, tol=tol)

    titles = (["GT", label, label2] if model2 is not None
              else ["GT", "pred", "pred vs GT"])
    if dense:
        titles += ["P(pipe) isosurface + GT centerlines", "P(structure) isosurface"]
    if show_bpa:
        titles += ["BPA"]
    if invnet is not None:
        titles += ["3DInvNet"]
    ncol = len(titles)
    gt_kind = lambda n: n.get("node_kind") or n.get("type")
    fig = make_subplots(rows=1, cols=ncol, specs=[[{"type": "scene"}] * ncol],
                        subplot_titles=titles, horizontal_spacing=0.008)
    # col 1: GT, plus halo GT as dotted orange lines
    for t in _draw_edges(gt_edges, gt_pos, strand_color=False, name="GT edge"):
        fig.add_trace(t, row=1, col=1)
    for t in _draw_nodes(gt_nodes, get_pos=_node_pos, get_kind=gt_kind):
        fig.add_trace(t, row=1, col=1)
    for t in _line_traces(halo_polys, "#b7791f", width=4, opacity=0.75, dash="dot"):
        fig.add_trace(t, row=1, col=1)
    # col 2: prediction
    for t in _draw_edges(scene.graph.edges, pr_pos, strand_color=True):
        fig.add_trace(t, row=1, col=2)
    for t in _draw_nodes(scene.graph.nodes, get_pos=lambda n: tuple(n.coord),
                         get_kind=lambda n: n.type):
        fig.add_trace(t, row=1, col=2)
    if model2 is not None:
        # col 3: second model
        for t in _draw_edges(scene2.graph.edges, pr2_pos, strand_color=True):
            fig.add_trace(t, row=1, col=3)
        for t in _draw_nodes(scene2.graph.nodes, get_pos=lambda n: tuple(n.coord),
                             get_kind=lambda n: n.type):
            fig.add_trace(t, row=1, col=3)
    else:
        # col 3: overlay, GT in gray
        for t in _draw_edges(gt_edges, gt_pos, strand_color=False, name="GT"):
            t.line.color = "#888"; t.line.width = 10; t.opacity = 0.45
            fig.add_trace(t, row=1, col=3)
        for t in _draw_edges(scene.graph.edges, pr_pos, strand_color=True):
            fig.add_trace(t, row=1, col=3)
        for t in _line_traces(halo_polys, "#b7791f", width=4, opacity=0.6, dash="dot"):
            fig.add_trace(t, row=1, col=3)

    col = 3
    notes = []
    if dense:
        # dense panels: isosurface plus GT centerlines
        col += 1
        thr_p, fb_p = auto_thr(dfields["P_pipe"], extract_cfg.pipe_prob_thr)
        fig.add_trace(_iso(dfields["P_pipe"], "#3182ce", thr_p), row=1, col=col)
        for t in _line_traces(gt_polys, "#22d3ee", width=5):
            fig.add_trace(t, row=1, col=col)
        for t in _line_traces(halo_polys, "#b7791f", width=3, opacity=0.6, dash="dot"):
            fig.add_trace(t, row=1, col=col)
        notes.append(f"pipe thr={thr_p:.3f}{' (pct fallback)' if fb_p else ''} "
                     f"max={dfields['P_pipe'].max():.2f}")
        col += 1
        lab = np.load(sample_dir / "dense" / "labels.npz")
        thr_s, fb_s = auto_thr(dfields["P_struct"], 0.5)
        fig.add_trace(_iso(dfields["P_struct"], "#dd6b20", thr_s), row=1, col=col)
        sgt = (lab["S_gt"] == 2).astype(np.float32)
        if sgt.any():
            fig.add_trace(_iso(sgt, "#48bb78", 0.5, opacity=0.35), row=1, col=col)
        notes.append(f"struct thr={thr_s:.3f}{' (pct fallback)' if fb_s else ''} "
                     f"max={dfields['P_struct'].max():.2f} GTvox={int(sgt.sum())}")
    braw = _bpa_zyx(sample_dir) if (show_bpa or invnet is not None) else None
    if show_bpa:
        col += 1
        disp = braw.copy()
        disp[:6] = 0.0                                    # mute top 3cm (display only)
        mx = float(disp.max())
        if mx > 0:
            disp /= mx
        thr_b, fb_b = auto_thr(disp, 0.45)
        fig.add_trace(_iso(disp, "#805ad5", thr_b), row=1, col=col)
        for t in _line_traces(gt_polys, "#22d3ee", width=5):
            fig.add_trace(t, row=1, col=col)
        notes.append(f"bpa thr={thr_b:.3f}{' (pct fallback)' if fb_b else ''}")
    if invnet is not None:
        col += 1
        with torch.no_grad():
            occ = invnet(torch.from_numpy(braw)[None, None].float().to(device)
                         )[0, 0].cpu().numpy()            # (z,y,x), sigmoid'd
        thr_i, fb_i = auto_thr(occ, 0.5)
        fig.add_trace(_iso(occ, "#e53e3e", thr_i), row=1, col=col)
        for t in _line_traces(gt_polys, "#22d3ee", width=5):
            fig.add_trace(t, row=1, col=col)
        notes.append(f"invnet thr={thr_i:.3f}{' (pct fallback)' if fb_i else ''}")

    n_res = scene.meta.get("crossings_resolved", 0)
    sid = sample_dir.name
    scenes_layout = {f"scene{'' if i == 0 else i + 1}": _scene3d(halo_margin)
                     for i in range(ncol)}
    fig.update_layout(**scenes_layout,
                      title=(sid if minimal else
                             f"{sid}  |  GT {len(gt_nodes)}n/{len(gt_edges)}e  |  "
                             f"pred {len(scene.graph.nodes)}n/{len(scene.graph.edges)}e  |  "
                             f"prec@{tol*100:.0f}cm={pr['prec']:.2f} "
                             f"rec@{tol*100:.0f}cm={pr['rec']:.2f}  |  "
                             f"crossings_resolved={n_res}"
                             + ("  |  " + " | ".join(notes) if notes else "")),
                      paper_bgcolor="#1a1a2e", font=dict(color="white"),
                      margin=dict(l=0, r=0, t=64, b=0), height=640)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_html, include_plotlyjs="cdn")
    extra2 = ({"prec2": pr2["prec"], "rec2": pr2["rec"]} if pr2 else {})
    return {**extra2, "stem": sample_dir.name, "gt_nodes": len(gt_nodes),
            "gt_edges": len(gt_edges),
            "pred_nodes": len(scene.graph.nodes), "pred_edges": len(scene.graph.edges),
            "prec": pr["prec"], "rec": pr["rec"], "n_halo_seg": len(halo_polys),
            "crossings_resolved": int(n_res)}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--splits", type=Path, default=None,
                   help="splits.json written by training (otherwise give --dirs)")
    p.add_argument("--schema", type=Path, default=Path("topocognnet/reconstructor/configs/schema.yaml"))
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--dirs", nargs="+", default=None,
                   help="sample directories (override --splits/--n), e.g."
                        " data/patches/env1_light_v2/env1_light_v2_00000{0..9}")
    p.add_argument("--split-key", default="test", help="key to read from splits.json")
    p.add_argument("--dense", action="store_true",
                   help="add P(pipe) and P(structure) isosurface panels with GT centerlines")
    p.add_argument("--bpa", action="store_true",
                   help="add a classic BPA panel as a physical reference (about 4 s per sample, CPU)")
    p.add_argument("--halo-margin", type=float, default=0.0,
                   help="draw GT pipes up to this distance (m) outside the core; halo pipes "
                        "echo but are unlabeled, and often explain false positives at the core edge")
    p.add_argument("--tol", type=float, default=0.03, help="prec/rec tolerance (m)")
    p.add_argument("--t-crop", type=int, default=0,
                   help="A-scan time crop; must match --t-crop used in training "
                        "(0 = none)")
    p.add_argument("--ckpt2", type=Path, default=None,
                   help="second model checkpoint; replaces the overlay panel with its prediction")
    p.add_argument("--label", default="pred", help="panel title for --ckpt model")
    p.add_argument("--label2", default="pred2", help="panel title for --ckpt2 model")
    p.add_argument("--invnet", type=Path, default=None,
                   help="3DInvNet checkpoint; adds a 3DInvNet panel (input = cached BPA)")
    p.add_argument("--minimal", action="store_true",
                   help="title = sample name only; index nav = names only; English only")
    p.add_argument("--centerline-thr", type=float, default=0.3)
    p.add_argument("--pipe-thr", type=float, default=0.5)
    p.add_argument("--junction-thr", type=float, default=0.4)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    schema = Schema.load(args.schema)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    mcfg = MultiTaskUNetConfig(**ckpt["cfg"]["model"])
    model = MultiTaskUNet(mcfg).to(device).eval()
    model.load_state_dict(ckpt["model"])
    model2 = None
    if args.ckpt2:
        ck2 = torch.load(args.ckpt2, map_location=device, weights_only=False)
        model2 = MultiTaskUNet(MultiTaskUNetConfig(**ck2["cfg"]["model"])).to(device).eval()
        model2.load_state_dict(ck2["model"])
    inv_model = None
    if args.invnet:
        from topocognnet.baselines.invnet3d.model import InvNet3D
        inv_model = InvNet3D().to(device).eval()
        sd = torch.load(args.invnet, map_location=device, weights_only=False)
        inv_model.load_state_dict(sd["model"] if "model" in sd else sd)
    ecfg = ExtractConfig(centerline_thr=args.centerline_thr,
                         pipe_prob_thr=args.pipe_thr,
                         junction_thr=args.junction_thr)

    if args.dirs:
        test_dirs = [Path(d) for d in args.dirs]
    elif args.splits is None:
        p.error("need --splits or --dirs")
    else:
        test_dirs = [Path(d) for d in
                     json.loads(args.splits.read_text())[args.split_key][:args.n]]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in test_dirs:
        try:
            r = make_html(d, model, schema, device, args.out / f"{d.name}.html",
                          extract_cfg=ecfg, dense=args.dense, show_bpa=args.bpa,
                          halo_margin=args.halo_margin, tol=args.tol,
                          t_crop=args.t_crop, invnet=inv_model,
                          minimal=args.minimal, model2=model2,
                          label=args.label, label2=args.label2)
            rows.append(r)
            print(f"  {r['stem']}: pred {r['pred_nodes']}n/{r['pred_edges']}e "
                  f"prec={r['prec']:.2f} rec={r['rec']:.2f} "
                  f"crossings_resolved={r['crossings_resolved']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  {d.name}: FAIL {exc}", flush=True)
    # gallery: sample table on the left, viewer on the right
    trs = "".join(
        f"<tr class=r onclick=\"show('{r['stem']}.html',this)\"><td>{r['stem']}</td>"
        f"<td>{r['gt_nodes']}n/{r['gt_edges']}e</td>"
        f"<td>{r['pred_nodes']}n/{r['pred_edges']}e</td>"
        f"<td>{r['prec']:.2f}</td><td>{r['rec']:.2f}</td><td>{r['n_halo_seg']}</td></tr>"
        for r in rows)
    first = f"{rows[0]['stem']}.html" if rows else ""
    (args.out / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Patch Reconstructor 3D preview</title><style>"
        "body{margin:0;font-family:system-ui;background:#12121f;color:#eee;"
        "display:grid;grid-template-columns:430px 1fr;height:100vh}"
        ".side{overflow:auto;border-right:1px solid #333}"
        "table{border-collapse:collapse;width:100%;font-size:12px}"
        "th{position:sticky;top:0;background:#1f2937;padding:6px;text-align:left}"
        "td{padding:5px 6px;border-bottom:1px solid #262636}"
        "tr.r{cursor:pointer}tr.r:hover{background:#1e293b}tr.sel{background:#334155}"
        "iframe{width:100%;height:100vh;border:0}</style>"
        "<div class=side><table><tr><th>sample<th>GT<th>pred<th>prec<th>rec<th>halo seg.</tr>"
        f"{trs}</table></div><iframe id=v src='{first}'></iframe>"
        "<script>function show(s,e){document.getElementById('v').src=s;"
        "document.querySelectorAll('tr.sel').forEach(t=>t.classList.remove('sel'));"
        "e.classList.add('sel')}</script>", encoding="utf-8")
    if args.minimal:
        (args.out / "index.html").write_text(
            "<!doctype html><meta charset=utf-8><title>Patch Reconstructor 3D preview</title><style>"
            "body{margin:0;font-family:system-ui;background:#12121f;color:#eee;"
            "display:grid;grid-template-columns:280px 1fr;height:100vh}"
            ".side{overflow:auto;border-right:1px solid #333}"
            "table{border-collapse:collapse;width:100%;font-size:13px}"
            "td{padding:6px 10px;border-bottom:1px solid #222;cursor:pointer;"
            "white-space:nowrap}"
            "tr.sel{background:#234}tr:hover{background:#1a2438}"
            "iframe{width:100%;height:100vh;border:0}</style>"
            "<div class=side><table>"
            + "".join(f"<tr class=r onclick=\"show('{r['stem']}.html',this)\">"
                      f"<td>{r['stem']}</td></tr>" for r in rows)
            + f"</table></div><iframe id=v src='{first}'></iframe>"
            "<script>function show(s,e){document.getElementById('v').src=s;"
            "document.querySelectorAll('tr.sel').forEach(t=>t.classList.remove('sel'));"
            "e.classList.add('sel')}"
            "document.querySelector('tr.r')&&document.querySelector('tr.r')"
            ".classList.add('sel')</script>")
    print(f"[visualize_graph] wrote {len(rows)} html -> {args.out}/index.html")


if __name__ == "__main__":
    main()
