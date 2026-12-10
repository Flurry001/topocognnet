"""Field Refiner inference: fused survey field -> refined field -> skeleton graph.

There is no topology step here (no attributes, endpoint pairing, pruning or closure). The final
skeletonization only exists so the graph-level metrics can score the output.

  python -m topocognnet.refiner.apply_field --ckpt runs/g_field.pt \
      --occ runs/sw/reconstructor/test/occ --out <dir> --maps map_env3_000 ...
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from .field_corrupt import NL, NZ


def find_occ(occ_dir: str, M: str) -> str:
    p = f"{occ_dir}/{M}_topofield_swocc.npz"
    if Path(p).exists():
        return p
    c = sorted(glob.glob(f"{occ_dir}/{M}_*_swocc.npz"))
    if not c:
        raise FileNotFoundError(f"{occ_dir} has no *_swocc.npz for {M}")
    return c[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--occ", default="runs/sw/reconstructor/test/occ")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--raw", action="store_true", help="skip the model and skeletonize the input field (baseline)")
    ap.add_argument("--maps", nargs="+", required=True)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    m = None
    if not a.raw:
        from monai.networks.nets import BasicUNet
        m = BasicUNet(spatial_dims=2, in_channels=NZ, out_channels=NZ,
                      features=(32, 64, 128, 256, 512, 32))
        m.load_state_dict(torch.load(a.ckpt, map_location=device))
        m = m.to(device).eval()

    from topocognnet.reconstructor.engine.eval_battery import skeleton_graph
    from scipy.ndimage import binary_dilation
    a.out.mkdir(parents=True, exist_ok=True)
    for M in a.maps:
        occ = np.load(find_occ(a.occ, M))["occ"].astype(np.float32)
        nl = min(NL, occ.shape[1], occ.shape[2])                   # 4 m survey: 800 px; 2 m survey: the field's own 448 px
        occ = occ[:, :nl, :nl]
        f = occ.reshape(NZ, 2, nl, nl).max(1)                    # -> 24 BEV depth bins
        if m is not None:
            with torch.no_grad():
                f = torch.sigmoid(m(torch.from_numpy(f)[None].to(device)))[0].cpu().numpy()
        mask = np.repeat(f > a.thr, 2, axis=0)                    # back to 48 depth bins
        nodes, edges = skeleton_graph(binary_dilation(mask, iterations=1))
        d = {"nodes": [{"id": n.id, "pos": list(n.coord), "node_kind": n.type} for n in nodes],
             "edges": [{"id": i, "u": e["u"], "v": e["v"],
                        "polyline": [list(p) for p in e["polyline"]],
                        "radius_profile": [0.02]} for i, e in enumerate(edges)]}
        (a.out / f"{M}_swgraph.json").write_text(json.dumps(d))
        print(f"done {M} {len(edges)} edges", flush=True)


if __name__ == "__main__":
    main()
