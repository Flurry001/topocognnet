"""Skeletonize fused occupancy fields (threshold 0.5) into graph JSON files."""
import json
import sys
import numpy as np
from pathlib import Path
from topocognnet.reconstructor.engine.eval_battery import skeleton_graph

out_dir = Path(sys.argv[1])
for M in sys.argv[2:]:
    f = out_dir / f"{M}_topofield_swocc.npz"
    occ = np.load(f)["occ"].astype(np.float32)[:, :800, :800] > 0.5
    nodes, edges = skeleton_graph(occ)
    d = {"nodes": [{"id": n.id, "pos": list(n.coord), "node_kind": n.type}
                   for n in nodes],
         "edges": [{"id": i, "u": e["u"], "v": e["v"],
                    "polyline": [list(p) for p in e["polyline"]],
                    "radius_profile": [0.04], "exists": True}
                   for i, e in enumerate(edges)]}
    (out_dir / f"{M}_skelgraph.json").write_text(json.dumps(d))
    print("skel", M, len(edges), "edges", flush=True)
