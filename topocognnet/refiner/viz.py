"""Visualize Graph Refiner examples as three 3D panels: noisy -> refined (merged pipes,
consensus radius, smooth centerline) -> clean GT, plus an HTML index page.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .pipe_refine import SegGNN, segments, feats, refine_graph, make_curriculum
from topocognnet.corruption.edge_corruptor import EdgeCorruptor
from topocognnet.corruption.map_apply import corrupt_map

NODE_COL = {"endpoint": "#48bb78", "junction": "#f6ad55", "bend": "#f6ad55"}


def _edges(fig, rc, edges, get_poly, col):
    """Old-style centerline drawing (lines, no radius)."""
    for e in edges:
        pl = np.asarray(get_poly(e), float)
        if len(pl) < 2:
            continue
        fig.add_trace(go.Scatter3d(x=pl[:, 2], y=pl[:, 1], z=pl[:, 0], mode="lines",
                                   line=dict(width=4, color=col), showlegend=False), 1, rc)


def _frames(T):
    """Per-point normal/binormal for a tube cross-section (T = unit tangents)."""
    ref = np.tile([1.0, 0.0, 0.0], (len(T), 1))
    ref[np.abs((T * ref).sum(1)) > 0.9] = [0.0, 1.0, 0.0]      # avoid ref parallel to tangent
    N = ref - (T * ref).sum(1, keepdims=True) * T
    N /= (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)
    return N, np.cross(T, N)


def _tube_mesh(fig, rc, edges, get_poly, get_rad, col, rscale, K=10):
    """Draw pipes as 3D tubes using each edge's radius_profile, as one Mesh3d per panel.

    Points are (z, y, x); plot axes x=col2, y=col1, z=col0.
    """
    Vx, Vy, Vz, I, J, Kk = [], [], [], [], [], []
    for e in edges:
        P = np.asarray(get_poly(e), float)
        if len(P) < 2:
            continue
        rad = np.asarray(get_rad(e), float) * rscale
        if rad.ndim == 0 or len(rad) != len(P):
            rad = np.full(len(P), float(np.mean(rad)))
        T = np.gradient(P, axis=0); T /= (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9)
        N, B = _frames(T)
        th = np.linspace(0, 2 * np.pi, K, endpoint=False)
        base = len(Vx)
        for i in range(len(P)):
            ring = P[i] + rad[i] * (np.cos(th)[:, None] * N[i] + np.sin(th)[:, None] * B[i])
            Vz += ring[:, 0].tolist(); Vy += ring[:, 1].tolist(); Vx += ring[:, 2].tolist()
        for i in range(len(P) - 1):
            for k in range(K):
                a = base + i * K + k; b = base + i * K + (k + 1) % K
                c = base + (i + 1) * K + k; d = base + (i + 1) * K + (k + 1) % K
                I += [a, a]; J += [b, d]; Kk += [d, c]                 # two triangles per quad
    if Vx:
        fig.add_trace(go.Mesh3d(x=Vx, y=Vy, z=Vz, i=I, j=J, k=Kk, color=col, opacity=1.0,
                                flatshading=True, showscale=False,
                                lighting=dict(ambient=0.55, diffuse=0.8, specular=0.2)), 1, rc)


def _nodes(fig, rc, nodes, get_pos, get_kind):
    xs, ys, zs, cs = [], [], [], []
    for n in nodes:
        p = get_pos(n); xs.append(p[2]); ys.append(p[1]); zs.append(p[0])
        cs.append(NODE_COL.get((get_kind(n) or "endpoint").lower(), "#a0aec0"))
    fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="markers",
                               marker=dict(size=3, color=cs), showlegend=False), 1, rc)


def draw(clean, noisy, refined, out, title, rscale=6.0, style="tube"):
    if style == "line":                                   # old style: centerlines + nodes, no radius
        sc = dict(xaxis=dict(range=[-0.3, 4.3], backgroundcolor="#1a1a2e"),
                  yaxis=dict(range=[-0.3, 4.3], backgroundcolor="#1a1a2e"),
                  zaxis=dict(range=[0.24, 0], backgroundcolor="#1a1a2e"),
                  bgcolor="#1a1a2e", aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.18),
                  camera=dict(eye=dict(x=1.4, y=-1.6, z=1.1)))
        suffix = ""
    else:                                                 # ISOTROPIC round-tube view with radius
        xr = 4.6; zlo, zhi = -0.24, 0.48
        sc = dict(xaxis=dict(range=[-0.3, 4.3], backgroundcolor="#1a1a2e"),
                  yaxis=dict(range=[-0.3, 4.3], backgroundcolor="#1a1a2e"),
                  zaxis=dict(range=[zhi, zlo], backgroundcolor="#1a1a2e"),
                  bgcolor="#1a1a2e", aspectmode="manual", aspectratio=dict(x=1, y=1, z=(zhi - zlo) / xr),
                  camera=dict(eye=dict(x=1.5, y=-1.5, z=0.8)))
        suffix = f"  |  radius&times;{rscale:g}"
    fig = make_subplots(rows=1, cols=3, specs=[[{"type": "scene"}] * 3],
                        subplot_titles=(f"noisy ({len(noisy['nodes'])}n {len(noisy['edges'])}e)",
                                        f"refined ({len(refined['nodes'])}n {len(refined['edges'])}e)",
                                        f"clean GT ({len(clean.nodes)}n {len(clean.edges)}e)"))
    panels = [(1, noisy["edges"], lambda e: e["polyline"], lambda e: e.get("radius_profile", [0.02]),
               "#63b3ed", noisy["nodes"], lambda n: n["pos"], lambda n: n.get("node_kind")),
              (2, refined["edges"], lambda e: e["polyline"], lambda e: e["radius_profile"],
               "#68d391", refined["nodes"], lambda n: n["pos"], lambda n: n.get("node_kind")),
              (3, clean.edges, lambda e: e.polyline, lambda e: e.radius_profile,
               "#a0aec0", clean.nodes, lambda n: n.pos, lambda n: getattr(n, "node_kind", "endpoint"))]
    for rc, edges, gp, gr, col, nodes, npos, nkind in panels:
        if style == "line":
            _edges(fig, rc, edges, gp, col)
        else:
            _tube_mesh(fig, rc, edges, gp, gr, col, rscale)
        _nodes(fig, rc, nodes, npos, nkind)
    fig.update_layout(scene=sc, scene2=sc, scene3=sc, paper_bgcolor="#16162a",
                      font=dict(color="#e2e8f0"), title=f"{title}{suffix}", margin=dict(l=0, r=0, t=55, b=0))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out, include_plotlyjs="cdn")


def _shape(g, level):
    pl = np.asarray(g.edges[0].polyline)
    if level == 1:
        return "straight"
    return "depth_step" if pl[:, 0].ptp() > 0.02 else "curved"


def build_index(cards, out):
    """Write one index page whose left TOC loads each example into an iframe on the right."""
    items = []
    last = None
    for i, c in enumerate(cards):
        grp = c["title"].split(" seed")[0].rsplit("|", 1)[0].strip()
        if grp != last:
            items.append(f'<div class="grp">{grp}</div>'); last = grp
        seed = c["title"].split("seed")[-1].strip()
        items.append(f'<a id="a{i}" onclick="show(\'{c["file"]}\',{i})">seed {seed}'
                     f'<span class="s">{c["ne"]}e&rarr;{c["re"]}e</span></a>')
    toc = "\n".join(items)
    html = f"""<!doctype html><meta charset=utf-8><title>Graph Refiner gallery</title>
<style>
 *{{box-sizing:border-box}}
 body{{margin:0;height:100vh;display:flex;background:#0f0f1e;color:#e2e8f0;
   font:14px/1.5 system-ui,sans-serif;overflow:hidden}}
 .side{{width:250px;flex:0 0 250px;overflow-y:auto;border-right:1px solid #2a2a44;padding:12px 0}}
 .side h1{{font-size:14px;margin:6px 16px 10px}} .side .sub{{color:#8aa0c8;font-size:11.5px;margin:0 16px 12px}}
 .grp{{color:#68d391;font-size:11px;text-transform:uppercase;letter-spacing:.05em;margin:14px 16px 4px}}
 .side a{{display:flex;justify-content:space-between;gap:8px;padding:6px 16px;cursor:pointer;
   color:#cbd5e1;text-decoration:none}}
 .side a:hover{{background:#1c1c33}} .side a.on{{background:#22335a;color:#fff;border-left:3px solid #68d391}}
 .side a .s{{color:#7a8bb0;font-size:11px}}
 .main{{flex:1;display:flex;flex-direction:column}} iframe{{flex:1;border:0;width:100%;background:#1a1a2e}}
</style>
<nav class="side">
 <h1>Graph Refiner</h1><div class="sub">noisy | refined | clean GT &mdash; {len(cards)} examples</div>
 {toc}
</nav>
<div class="main"><iframe id="view" src="{cards[0]['file']}"></iframe></div>
<script>
 function show(f,i){{document.getElementById('view').src=f;
   document.querySelectorAll('.side a').forEach(a=>a.classList.remove('on'));
   document.getElementById('a'+i).classList.add('on');}}
 document.getElementById('a0').classList.add('on');
</script>"""
    Path(out).write_text(html)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corr", default="checkpoints/corruption_injector/edge_diffusion.pt")
    ap.add_argument("--out", default="runs/viz")
    ap.add_argument("--n1", type=int, default=8, help="number of L1 examples")
    ap.add_argument("--n2", type=int, default=8, help="number of L2 examples")
    args = ap.parse_args()
    corr = EdgeCorruptor(args.corr, seed=0)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    cards = []
    for level, n, ck, base in [(1, args.n1, "runs/seggnn_l1.pt", 600000),
                               (2, args.n2, "runs/seggnn_l2.pt", 700000)]:
        model = SegGNN(); model.load_state_dict(torch.load(ck, map_location="cpu")); model.eval()
        for s in range(base, base + n):
            g = make_curriculum(s, level); corr.rng = np.random.default_rng(s)
            noisy, _ = corrupt_map(g, corr)
            refined = refine_graph(model, noisy, "cpu")
            sh = _shape(g, level)
            fn = f"L{level}_{sh}_{s}.html"
            draw(g, noisy, refined, f"{args.out}/{fn}", f"L{level} {sh}  seed {s}")
            cards.append(dict(title=f"L{level} | {sh} | seed {s}", file=fn,
                              nn=len(noisy["nodes"]), ne=len(noisy["edges"]),
                              rn=len(refined["nodes"]), re=len(refined["edges"]),
                              cn=len(g.nodes), ce=len(g.edges)))
            print(f"  {fn}: noisy {len(noisy['edges'])}e -> refined {len(refined['edges'])}e")
    build_index(cards, f"{args.out}/index.html")
    print(f"wrote {len(cards)} examples + index.html to {args.out}")


if __name__ == "__main__":
    main()
