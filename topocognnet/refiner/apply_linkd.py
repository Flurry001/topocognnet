"""Graph Refiner linking stage (the Linker) applied to Completer output graphs.

Scores endpoint candidates, matches them one-to-one and only adds edges (cubic Hermite along both end
tangents); a T link splits the target edge. Degree-2 nodes from linking are merged before writing, and
<map>_linkd.json lists the added links. --attr-source fills missing confidence / p_low from the occupancy
field (field), from the sliding-window graph (sw), or with 1.0 (none); auto tries them in that order.

  python -m topocognnet.refiner.apply_linkd --ckpt checkpoints/graph_refiner/linker.pt \\
      --graph-dir <completer_dir> --out <linker_dir> --maps map_env3_000 ...
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import linkd as L
from .bev import IN_CH_LEAN, rasterize_bev_input

SW_ATTR = Path(os.environ.get("SW_ATTR_DIR", "runs/sw/reconstructor/train/attr"))
SW_PLAIN = Path(os.environ.get("SW_OCC_DIR", "runs/sw/reconstructor/train/occ"))
# occ / R field directories must come from the same Patch Reconstructor as the graphs (SW_OCC_DIR / SW_EXTRA_DIR).
SWOCC_DIRS = ([Path(os.environ["SW_OCC_DIR"])] if os.environ.get("SW_OCC_DIR")
              else [SW_PLAIN, SW_ATTR])
EXTRA_DIR = Path(os.environ.get("SW_EXTRA_DIR", "runs/sw/reconstructor/train/extra"))


def load_model(ckpt_path, bev_ckpt, device, gate_mode=None, gate_sort=None, gate_fit=None,
               gate_near=None, bev_topo=False):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    bev_path = bev_ckpt or ck.get("bev_ckpt")
    bev = L.BevFeat(bev_path, device)
    bev.topo = bool(bev_topo)
    if bev.f_dim != cfg["f_dim"]:
        raise SystemExit(f"BEV feature dim {bev.f_dim} does not match the trained {cfg['f_dim']} (bev ckpt {bev_path})")
    if ck.get("bev_in_ch") is not None and ck["bev_in_ch"] != bev.in_ch:
        print(f"[warn] bev in_ch {bev.in_ch} != trained {ck['bev_in_ch']} ({bev_path})", flush=True)
    m = L.LinkD(cfg["f_dim"], cfg["g_dim"], cfg["e_dim"], cfg["ns"], cfg["d"], cfg["layers"], cfg["heads"])
    m.load_state_dict(ck["model"]); m.to(device).eval()
    const = ck.get("const", {})
    # gate features follow the ckpt g_dim; gate shape, ordering and fit window default to the ckpt
    g_tr = dict(const.get("GATE") or {})
    feats = cfg["g_dim"] == L.G_BASE + L.G_EXTRA
    if cfg["g_dim"] != L.G_BASE and not feats:
        raise SystemExit(f"ckpt g_dim={cfg['g_dim']} is neither {L.G_BASE} nor {L.G_BASE + L.G_EXTRA}")
    L.set_gate(gate_mode or g_tr.get("mode", "cone"), feats,
               gate_sort or g_tr.get("sort", "mah"), gate_fit or g_tr.get("fit", "adapt"),
               gate_near if gate_near is not None else g_tr.get("near"))
    for k in ("K", "NS", "G_DIM", "E_DIM"):
        if k in const and const[k] != getattr(L, k):
            raise SystemExit(f"linkd.{k}={getattr(L, k)} does not match the trained {const[k]}")
    return m, bev, ck


def find_swocc(M):
    for d in SWOCC_DIRS:
        p = d / f"{M}_topofield_swocc.npz"
        if p.exists():
            return p
    return None


def with_attrs(G, M, source, sw_graph):
    """Add edge attributes as chosen by --attr-source; returns (graph, source used)."""
    has = any("p_low" in e for e in G.get("edges", []))
    if has and source in ("auto", "keep"):
        return G, "graph"
    order = {"auto": ["field", "sw", "none"], "field": ["field"], "sw": ["sw"], "none": ["none"]}[source]
    for src in order:
        if src == "field":
            p = find_swocc(M)
            if p is None:
                continue
            occ = np.load(p)["occ"][:, :L.NL, :L.NL]
            pe = EXTRA_DIR / f"{M}_topofield_extra.npz"
            R = np.load(pe)["R"][:, :L.NL, :L.NL] if pe.exists() else None
            G2 = L.derive_attrs_from_occ(G, occ, R)
            tag = f"field({p.parent.name}{'+R' if R is not None else ''})"
            if R is None and sw_graph is not None and any("p_low" in e for e in sw_graph.get("edges", [])):
                # Without an R field the Completer's 40 mm placeholder radius would survive, so take radii
                # from the sliding-window graph by geometric matching (confidence still from occupancy).
                by_id = {e.get("id"): e for e in L.transfer_attrs_from_graph(G, sw_graph).get("edges", [])}
                for e2 in G2.get("edges", []):
                    e3 = by_id.get(e2.get("id"))
                    if e3 is not None and e3.get("radius_profile"):
                        e2["radius_profile"] = e3["radius_profile"]
                tag += "+r:sw"
            return G2, tag
        if src == "sw":
            if sw_graph is None or not any("p_low" in e for e in sw_graph.get("edges", [])):
                continue
            return L.transfer_attrs_from_graph(G, sw_graph), "sw-transfer"
        if src == "none":
            return G, "none(1.0)"
    raise SystemExit(f"{M}: attribute source {source} is not available")


def canonical(G, keep_attrs=False):
    nodes = [{"id": int(n["id"]), "pos": [float(x) for x in n["pos"]],
              "node_kind": str(n.get("node_kind", "endpoint"))} for n in G["nodes"]]
    edges = []
    for i, e in enumerate(G["edges"]):
        d = {"id": i, "u": int(e["u"]), "v": int(e["v"]),
             "polyline": [[float(x) for x in p] for p in e["polyline"]],
             "radius_profile": [float(r) for r in (e.get("radius_profile") or [0.04])]}
        if keep_attrs:
            for k in ("confidence", "p_low", "length", "depth_profile", "linkd_score"):
                if k in e:
                    d[k] = e[k]
        edges.append(d)
    return {"nodes": nodes, "edges": edges}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-dir", type=Path, default=Path("runs/refine/1_completer"))
    ap.add_argument("--suffix", default="_swgraph.json", help="suffix of the input graph files")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bev-ckpt", default=None, help="Completer checkpoint (default: the bev_ckpt stored in --ckpt)")
    ap.add_argument("--bev-topo", action="store_true",
                    help="the Completer uses the topology input layout (30 channels = 27 lean + 3 topology planes). "
                         "Another layout has the same channel count, so this must be set explicitly")
    ap.add_argument("--sw", type=Path, default=None,
                    help=f"sliding-window graph directory for BEV input; default {SW_ATTR}, else {SW_PLAIN}, else the input graph")
    ap.add_argument("--attr-source", default="auto", choices=["auto", "field", "sw", "none", "keep"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--maps", nargs="+", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--method", default="greedy", choices=["greedy", "blossom"])
    ap.add_argument("--passes", type=int, default=2, help="linking passes; later passes can link to bridges added earlier")
    ap.add_argument("--gate", default=None, choices=["cone", "kalman"],
                    help="candidate gate (default: as trained). kalman = tube gate that narrows with observed track length")
    ap.add_argument("--gate-sort", default=None, choices=["mah", "score"], help="candidate order inside the kalman gate (default: as trained)")
    ap.add_argument("--gate-fit", default=None, choices=["adapt", "max"], help="track fit window (default: as trained)")
    ap.add_argument("--gate-near", type=float, default=None,
                    help="near-field bypass radius of the kalman gate in m (default: as trained)")
    ap.add_argument("--track-extend", action="store_true",
                    help="after each pass merge degree-2 nodes so linked fragments are refit as longer tracks "
                         "with narrower gates; use with --passes 4")
    ap.add_argument("--keep-attrs", action="store_true", help="keep extra fields such as confidence and p_low in the output")
    ap.add_argument("--keep-deg2", action="store_true",
                    help="keep degree-2 nodes created by linking (default: merge them so only endpoints and junctions remain)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    model, bev, ck = load_model(args.ckpt, args.bev_ckpt, device, args.gate, args.gate_sort,
                                args.gate_fit, args.gate_near, bev_topo=args.bev_topo)
    print(f"[apply_linkd] ckpt={args.ckpt} (ep {ck.get('epoch')}, val F={ck.get('val', {}).get('F', float('nan')):.3f}) "
          f"bev={ck.get('bev_ckpt') if args.bev_ckpt is None else args.bev_ckpt} in_ch={bev.in_ch} "
          f"device={device} thr={args.thr} method={args.method} passes={args.passes} "
          f"gate={L.GATE} G_DIM={L.G_DIM} track_extend={args.track_extend}", flush=True)
    if args.sw is None:
        args.sw = SW_ATTR if SW_ATTR.is_dir() else (SW_PLAIN if SW_PLAIN.is_dir() else None)
    args.out.mkdir(parents=True, exist_ok=True)
    for M in args.maps:
        dst = args.out / f"{M}{args.suffix}"
        if dst.exists() and not args.overwrite:
            print("skip", M, flush=True); continue
        t0 = time.time()
        G = json.loads((args.graph_dir / f"{M}{args.suffix}").read_text())
        sw_graph = None
        if args.sw is not None and (args.sw / f"{M}_skelgraph.json").exists():
            sw_graph = json.loads((args.sw / f"{M}_skelgraph.json").read_text())
        G, attr_src = with_attrs(G, M, args.attr_source, sw_graph)
        # rasterize with the lean 27-channel layout when the Completer expects it
        x = rasterize_bev_input(sw_graph if sw_graph is not None else G,
                                lean=(getattr(bev, "in_ch", None) == IN_CH_LEAN),
                                topo=bool(getattr(bev, "topo", False)))
        n_e0, n_n0 = len(G["edges"]), len(G["nodes"])
        cur = G; all_links = []
        for ps in range(max(1, args.passes)):
            it = L.build_item_tensors(cur, "auto")
            if not it["ends"]:
                break
            probs = L.score_item(model, bev, it, x, device)
            links = L.decode_links(it, probs, thr=args.thr, method=args.method)
            if not links:
                break
            for l in links:
                en = it["ends"][l["i"]]
                rec = dict(pass_=ps + 1, type="end" if l["type"] == L.TYPE_END else "T",
                           score=round(float(l["score"]), 4), p=[round(float(v), 4) for v in en["p"]])
                if l["type"] == L.TYPE_END:
                    rec["q"] = [round(float(v), 4) for v in it["ends"][l["j"]]["p"]]
                else:
                    rec["q"] = [round(float(v), 4) for v in l["q"]]; rec["snap"] = int(l["snap"])
                rec["len"] = round(float(np.linalg.norm(np.asarray(rec["q"]) - np.asarray(rec["p"]))), 3)
                all_links.append(rec)
            cur = L.apply_links(cur, it, links)
            if args.track_extend:
                cur = L.merge_degree2(cur)
        out = canonical(cur if args.keep_deg2 else L.merge_degree2(cur), args.keep_attrs)
        dst.write_text(json.dumps(out))
        (args.out / f"{M}_linkd.json").write_text(json.dumps(dict(
            map=M, attr_source=attr_src, bev_source="sw" if sw_graph is not None else "graph",
            gate=dict(L.GATE), track_extend=bool(args.track_extend),
            n_ends=len(L.endpoints(L.prep_edges(G))[0]), links=all_links), indent=1))
        n_end = sum(1 for l in all_links if l["type"] == "end"); n_t = len(all_links) - n_end
        print(f"done {M} edges {n_e0}->{len(out['edges'])} nodes {n_n0}->{len(out['nodes'])} | "
              f"links {len(all_links)} (end {n_end}, T {n_t}) | attrs={attr_src} "
              f"bev_src={'sw' if sw_graph is not None else 'graph'} | {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
