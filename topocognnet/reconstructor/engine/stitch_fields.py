"""Sliding-window fusion: run the Patch Reconstructor on overlapping 32 cm windows and blend the dense
fields with 2D Hann weights into one survey field, then extract the graph once. Antennas lie on a global
2 cm grid, so every grid-aligned window is reassembled from existing patch scans.

  python -m topocognnet.reconstructor.engine.stitch_fields --map data/maps/<map> \
      --ckpt <ckpt.pt> --t-crop 656 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
import torch

from ..data.dataset import _GATE_S
from ..data.config import DatasetConfig
from ..data.scene_schema import Volume
from ..graph.extract import ExtractConfig, extract_graph
from ..models.heads import activate
from ..models.multitask_unet import MultiTaskUNet, MultiTaskUNetConfig


_KIND_MAP = {"branch": "junction"}


def scene_to_graph_dict(scene) -> dict:
    """Patch Reconstructor Scene -> Graph Refiner graph dict. Edge geometry lives on Pipes (edge.pipe_ids)."""
    if scene is None:
        return {"nodes": [], "edges": []}
    pipes = {p.id: p for p in scene.pipes}
    nodes = [{"id": int(n.id), "pos": [float(c) for c in n.coord],
              "node_kind": _KIND_MAP.get(str(n.type).lower(), str(n.type).lower())}
             for n in scene.graph.nodes]
    edges = []
    for e in scene.graph.edges:
        for pid in (e.pipe_ids or []):
            p = pipes.get(pid)
            if p is None or len(p.centerline) < 2:
                continue
            pl = [[float(v) for v in q] for q in p.centerline]
            edges.append({"id": len(edges), "u": int(e.u), "v": int(e.v), "polyline": pl,
                          "radius_profile": [float(p.radius)] * len(pl),
                          "material": getattr(p, "material", "UNK")})
    return {"nodes": nodes, "edges": edges}

PATCH_M = 0.32
N_ANT = 16                    # antennas per patch axis
VOX_PER_ANT = 4               # 2 cm antenna step / 0.5 cm voxels
_PRE = re.compile(r"p(\d+)_(\d+)")

# channel layout of the fused fields, in extract_graph argument order
CH_SLICES = {"S": slice(0, 3), "L": slice(3, 4), "R": slice(4, 5), "T": slice(5, 8),
             "J": slice(8, 9), "Jt": slice(9, 13), "M": slice(13, 21)}
N_CH = 21


class MapAScans:
    """Gated, unnormalized A-scans of all patches of a map, placed on the global antenna grid."""

    def __init__(self, map_dir: Path):
        man = json.loads((map_dir / "manifest.json").read_text())
        self.grid = int(man["grid"])
        N = self.grid * N_ANT
        # the number of time samples comes from the first patch
        self.A: np.ndarray | None = None
        self.have = np.zeros((self.grid, self.grid), bool)
        for pdir in sorted((map_dir / "patches").iterdir()):
            m = _PRE.match(pdir.name)
            if not m or not (pdir / "physics" / "scan.h5").exists():
                continue
            r, c = int(m.group(1)), int(m.group(2))
            with h5py.File(pdir / "physics" / "scan.h5", "r") as f:
                a = f["ascan"][:].astype(np.float32)
            if self.A is None:
                self.A = np.zeros((N, N, a.shape[-1]), np.float32)
            elif a.shape[-1] != self.A.shape[-1]:
                raise ValueError(
                    f"{pdir.name}: n_t={a.shape[-1]} differs from the other patches "
                    f"({self.A.shape[-1]}) of this map")
            a[:, :, :_GATE_S] = 0.0                     # gate here; normalize per window
            self.A[r * N_ANT:(r + 1) * N_ANT, c * N_ANT:(c + 1) * N_ANT] = a
            self.have[r, c] = True
        if self.A is None:
            self.A = np.zeros((N, N, 417), np.float32)  # empty map

    def window(self, gy0: int, gx0: int, normalize: bool = True) -> np.ndarray | None:
        """16x16 window at antenna offset (gy0, gx0), max-normalized; None if a patch is missing.

        normalize=False returns the raw window so _win_ascan can crop before normalizing.
        """
        r0, r1 = gy0 // N_ANT, (gy0 + N_ANT - 1) // N_ANT
        c0, c1 = gx0 // N_ANT, (gx0 + N_ANT - 1) // N_ANT
        if not self.have[r0:r1 + 1, c0:c1 + 1].all():
            return None
        w = self.A[gy0:gy0 + N_ANT, gx0:gx0 + N_ANT].copy()
        if not normalize:
            return w[None]
        mx = np.abs(w).max()
        if mx > 0:
            w /= mx
        return w[None]                                   # (1,16,16,417)


def _win_ascan(ma: "MapAScans", gy: int, gx: int, t_crop: int) -> np.ndarray | None:
    """Window A-scan identical to data.dataset.load_ascan: crop [_GATE_S:t_crop], then max-normalize."""
    w = ma.window(gy, gx, normalize=False)
    if w is None:
        return None
    if t_crop and w.shape[-1] > t_crop:
        w = w[..., _GATE_S:t_crop]
    mx = np.abs(w).max()
    if mx > 0:
        w = w / mx
    return w                                             # (1,16,16,T)


def _cscan_cube(win: np.ndarray) -> torch.Tensor:
    """A-scan window (1,16,16,T) -> raw time-domain C-scan volume (1,48,64,64), as in training.

    Computed on CPU like the training dataloader; GPU interpolation is not bit-identical.
    """
    import torch.nn.functional as _F
    t = torch.from_numpy(np.ascontiguousarray(win[0])).float()
    t = t / t.abs().max().clamp_min(1e-6)
    return _F.interpolate(t.permute(2, 0, 1)[None, None], size=(48, 64, 64),
                          mode="trilinear", align_corners=False)[0]


def hann2d(n: int = 64, floor: float = 0.05) -> np.ndarray:
    h = np.hanning(n).astype(np.float32)
    w = np.outer(h, h)
    return np.maximum(w, floor)          # floor keeps the outer map edge defined


@torch.no_grad()
def fuse_map(map_dir: Path, model, device, *, stride_ant: int = 8,
             batch: int = 8, t_crop: int = 0,
             extra_out: dict | None = None,
             feed: str = "ascan") -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window forward passes with Hann fusion. Returns (fields [21,48,H,W], weight [H,W]).

    If extra_out is a dict it also receives:
      cnt (H,W) uint8   number of windows covering each column
      var (48,H,W) f32  Hann-weighted variance of P(pipe) across windows
    feed="cscan" is for PR-Inv, which reads the raw C-scan volume (see _cscan_cube) through its
    second (BPA) input; feeding classic BPA there gives wrong results without an error.
    """
    if feed not in ("ascan", "cscan"):
        raise ValueError(f"feed must be ascan or cscan, got {feed!r}")
    ma = MapAScans(map_dir)
    N = ma.grid * N_ANT
    H = W = ma.grid * N_ANT * VOX_PER_ANT
    acc = np.zeros((N_CH, 48, H, W), np.float32)
    wacc = np.zeros((H, W), np.float32)
    w2d = hann2d(64)
    want_extra = extra_out is not None
    if want_extra:
        cnt = np.zeros((H, W), np.uint8)
        acc2 = np.zeros((48, H, W), np.float32)

    offs = [(gy, gx) for gy in range(0, N - N_ANT + 1, stride_ant)
            for gx in range(0, N - N_ANT + 1, stride_ant)]
    todo = []
    for gy, gx in offs:
        if feed == "cscan":
            win = _win_ascan(ma, gy, gx, t_crop)
            if win is not None:
                todo.append((gy, gx, win))
            continue
        win = ma.window(gy, gx)
        if win is not None:
            if t_crop and win.shape[-1] > t_crop:
                # crop and renormalize as load_ascan(t_crop) does in training
                win = win[..., _GATE_S:t_crop]
                m = float(np.abs(win).max())
                if m > 0:
                    win = win / m
            todo.append((gy, gx, win))
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        x = torch.from_numpy(np.stack([w for _, _, w in chunk])).float().to(device)
        if feed == "cscan":
            bpa = torch.stack([_cscan_cube(w) for _, _, w in chunk]).to(device)
            a = activate(model(x, bpa))
        else:
            a = activate(model(x))
        f = torch.cat([a["S"], a["L"], a["R"], a["T"], a["J"], a["Jt"], a["M"]],
                      dim=1).cpu().numpy()               # (B,21,48,64,64)
        for (gy, gx, _), fb in zip(chunk, f):
            vy, vx = gy * VOX_PER_ANT, gx * VOX_PER_ANT
            acc[:, :, vy:vy + 64, vx:vx + 64] += fb * w2d
            wacc[vy:vy + 64, vx:vx + 64] += w2d
            if want_extra:
                cnt[vy:vy + 64, vx:vx + 64] += 1
                acc2[:, vy:vy + 64, vx:vx + 64] += fb[1] ** 2 * w2d
    fields = acc / np.maximum(wacc, 1e-6)
    fields[:, :, wacc <= 0] = 0.0
    if want_extra:
        var = acc2 / np.maximum(wacc, 1e-6) - fields[1] ** 2
        np.maximum(var, 0.0, out=var)
        var[:, wacc <= 0] = 0.0
        extra_out["cnt"] = cnt
        extra_out["var"] = var
    return fields, wacc


def extract_global(fields: np.ndarray, schema, *, cfg: ExtractConfig | None = None):
    """Extract one graph from the fused fields and return a Scene."""
    g = lambda k: fields[CH_SLICES[k]]
    S = g("S")
    T = g("T")
    T = T / np.maximum(np.linalg.norm(T, axis=0, keepdims=True), 1e-6)  # renormalize after fusion
    H, W = fields.shape[2], fields.shape[3]
    V = Volume(shape=[48, H, W], spacing=[0.005, 0.005, 0.005], origin=[0.0, 0.0, 0.0])
    return extract_graph(S, g("L")[0], g("R")[0], T, g("J")[0], g("Jt"), g("M"),
                         volume=V, schema=schema, cfg=cfg or ExtractConfig())


def split_passovers(g: dict, *, dz_gap: float = 0.03, align_min: float = 0.7) -> dict:
    """Split false crossings by depth, without strand embeddings.

    If the four arms of a junction form two collinear pairs separated in depth by more than dz_gap,
    it is a pass-over: weld each pair into one edge and remove the junction."""
    import numpy as np
    nodes = {n["id"]: n for n in g["nodes"]}
    by_node: dict[int, list[dict]] = {}
    for e in g["edges"]:
        by_node.setdefault(e["u"], []).append(e)
        by_node.setdefault(e["v"], []).append(e)

    def arm_info(e, nid):
        pl = np.asarray(e["polyline"], float)
        if e["v"] == nid:
            pl = pl[::-1]
        k = min(len(pl) - 1, 6)
        d = pl[k] - pl[0]
        n = np.linalg.norm(d[1:])
        return pl[:k + 1, 0].mean(), (d[1:] / n if n > 1e-9 else np.zeros(2))

    removed = set()
    for nid, arms in by_node.items():
        if len(arms) != 4 or nid in removed:
            continue
        infos = [arm_info(e, nid) for e in arms]
        zs = np.array([z for z, _ in infos])
        order = np.argsort(zs)
        lo, hi = order[:2], order[2:]
        if zs[hi].min() - zs[lo].max() < dz_gap:
            continue
        ok = True
        for grp in (lo, hi):
            d0, d1 = infos[grp[0]][1], infos[grp[1]][1]
            if abs(float(np.dot(d0, d1))) < align_min or np.dot(d0, d1) > -align_min:
                ok = False          # the two arms of a pair must continue each other
        if not ok:
            continue
        for grp in (lo, hi):
            e0, e1 = arms[grp[0]], arms[grp[1]]
            pl0 = e0["polyline"] if e0["v"] == nid else e0["polyline"][::-1]
            pl1 = e1["polyline"] if e1["u"] == nid else e1["polyline"][::-1]
            new_e = {"id": -1, "u": e0["u"] if e0["v"] == nid else e0["v"],
                     "v": e1["v"] if e1["u"] == nid else e1["u"],
                     "polyline": list(pl0) + list(pl1)[1:],
                     "radius_profile": list(e0.get("radius_profile", [])) +
                                       list(e1.get("radius_profile", []))[1:],
                     "material": e0.get("material", "UNK")}
            g["edges"].append(new_e)
        drop = {id(e) for gi in (lo, hi) for e in [arms[gi[0]], arms[gi[1]]]}
        g["edges"] = [e for e in g["edges"] if id(e) not in drop]
        removed.add(nid)
    g["nodes"] = [n for n in g["nodes"] if n["id"] not in removed]
    for i, e in enumerate(g["edges"]):
        e["id"] = i
    return g


def merge_close_junctions(g: dict, r: float = 0.12) -> dict:
    """Merge junction nodes closer than r into their centroid (fused J peaks can split into several)."""
    import numpy as np
    jn = [n for n in g["nodes"] if str(n.get("node_kind", "")).lower() == "junction"]
    if len(jn) < 2:
        return g
    pos = np.array([n["pos"] for n in jn], float)
    used = np.zeros(len(jn), bool)
    remap: dict[int, int] = {}
    for i in range(len(jn)):
        if used[i]:
            continue
        grp = np.where(np.linalg.norm(pos - pos[i], axis=1) < r)[0]
        grp = grp[~used[grp]]
        used[grp] = True
        if len(grp) < 2:
            continue
        keep = jn[grp[0]]
        keep["pos"] = [float(x) for x in pos[grp].mean(0)]
        for gi in grp[1:]:
            remap[jn[gi]["id"]] = keep["id"]
    if not remap:
        return g
    for e in g["edges"]:
        e["u"] = remap.get(e["u"], e["u"])
        e["v"] = remap.get(e["v"], e["v"])
    g["edges"] = [e for e in g["edges"] if e["u"] != e["v"]]
    kept_ids = {e["u"] for e in g["edges"]} | {e["v"] for e in g["edges"]}
    g["nodes"] = [n for n in g["nodes"] if n["id"] not in remap and
                  (n["id"] in kept_ids or str(n.get("node_kind", "")).lower() == "junction")]
    for i, e in enumerate(g["edges"]):
        e["id"] = i
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("topocognnet/reconstructor/configs/default.yaml"))
    ap.add_argument("--stride", type=int, default=8, help="window step in antennas; 8 = 16 cm, half-window overlap")
    ap.add_argument("--t-crop", type=int, default=0,
                    help="time crop used in training (656 for the released models); 0 = no crop")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--save-fields", action="store_true",
                    help="save the fused P(pipe) volume as <map>_topofield_swocc.npz "
                         "(same format as sw_vox, read by map_battery)")
    ap.add_argument("--save-extra", type=Path, default=None,
                    help="also save R=fields[4], L=fields[3], J=fields[8] (fp16), cnt (uint8, (H,W)) and "
                         "var (fp16) to <dir>/<map>_topofield_extra.npz; "
                         "independent of --save-fields")
    ap.add_argument("--skip-extract", action="store_true",
                    help="fuse only, without extraction or swgraph.json (for reruns with --save-extra)")
    ap.add_argument("--backbone", choices=["auto", "multitask", "invnet_topo"],
                    default="auto",
                    help="auto: use cfg.model.backbone from the checkpoint; invnet_topo (PR-Inv) is fed "
                         "through the BPA input, anything else is multitask (A-scan input)")
    ap.add_argument("--feed", choices=["auto", "ascan", "cscan"], default="auto",
                    help="input mode. auto: multitask -> ascan, invnet_topo -> cscan (raw time-domain "
                         "volume, as in PR-Inv training). Do not feed classic BPA to PR-Inv")
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    mcfg = ck["cfg"]["model"]
    backbone = args.backbone
    if backbone == "auto":
        backbone = ("invnet_topo" if str(mcfg.get("backbone", "")) == "invnet_topo"
                    else "multitask")
    feed = args.feed
    if feed == "auto":
        feed = "cscan" if backbone == "invnet_topo" else "ascan"
    if backbone == "invnet_topo" and not mcfg.get("use_bpa", False):
        raise ValueError("an invnet_topo checkpoint needs cfg.model.use_bpa=True, otherwise its BPA input is never fed")
    model = MultiTaskUNet(MultiTaskUNetConfig(**mcfg)).to(device).eval()
    model.load_state_dict(ck["model"])
    schema = DatasetConfig.from_yaml(args.config).schema
    print(f"[sw] backbone={backbone} (cfg={mcfg.get('backbone')}) feed={feed} "
          f"t_crop={args.t_crop} stride={args.stride}", flush=True)

    import time
    t0 = time.time()
    extra: dict | None = {} if args.save_extra is not None else None
    fields, wacc = fuse_map(args.map, model, device, stride_ant=args.stride,
                            t_crop=args.t_crop, extra_out=extra, feed=feed)
    t1 = time.time()
    if args.save_extra is not None:
        import os
        args.save_extra.mkdir(parents=True, exist_ok=True)
        dst = args.save_extra / f"{args.map.name}_topofield_extra.npz"
        tmp = dst.with_name(dst.name + ".tmp")
        with open(tmp, "wb") as fh:                    # write then rename, so a killed job leaves no partial file
            np.savez_compressed(fh,
                                R=fields[4].astype(np.float16),
                                L=fields[3].astype(np.float16),
                                J=fields[8].astype(np.float16),
                                cnt=extra["cnt"],
                                var=extra["var"].astype(np.float16))
        os.replace(tmp, dst)
    if args.save_fields:
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out / f"{args.map.name}_topofield_swocc.npz",
                            occ=fields[1].astype(np.float16))   # pipe channel of S
    if args.skip_extract:
        print(f"[sw] {args.map.name}: fuse {t1-t0:.0f}s (extract skipped)", flush=True)
        return
    scene = extract_global(fields, schema)
    t2 = time.time()
    gd = scene_to_graph_dict(scene)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.map.name}_swgraph.json").write_text(json.dumps(gd))
    print(f"[sw] {args.map.name}: fuse {t1-t0:.0f}s extract {t2-t1:.0f}s  "
          f"nodes={len(gd['nodes'])} edges={len(gd['edges'])}", flush=True)


if __name__ == "__main__":
    main()
