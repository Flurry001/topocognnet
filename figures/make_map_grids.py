"""Paper figures built from the panels of figures/render_map_panels.py:
  fusion_sw.png: without vs with sliding-window fusion, one survey per test set
  pipeline_chain.png: ground truth, BPA, stitched patches, sliding window, Graph Refiner

  python figures/make_map_grids.py
"""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
SRC = "runs/figures/map_panels"
W, DPI = 3.5, 600


def grid(maps, setnames, panels, labels, out, lab_w=0.80, top=0.13, gap=0.010,
         by_col=True, bold=()):
    """by_col=True: columns are maps and rows are panels; otherwise transposed."""
    nr, nc = (len(panels), len(maps)) if by_col else (len(maps), len(panels))
    get = (lambda r, c: (maps[c], panels[r])) if by_col else (lambda r, c: (maps[r], panels[c]))
    rlab = labels if by_col else setnames
    clab = setnames if by_col else labels
    im0 = Image.open(f"{SRC}/{maps[0]}_{panels[0]}.png")
    ar = im0.height / im0.width
    cell = (W - lab_w) / nc
    rowh = cell * ar
    H = nr * rowh + top
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    for r in range(nr):
        y1 = 1 - (top + r * rowh) / H
        y0 = y1 - rowh / H
        fig.text((lab_w - 0.05) / W, (y0 + y1) / 2, rlab[r], ha="right", va="center",
                 fontsize=5.4, color="#111827",
                 fontweight="bold" if rlab[r] in bold else "normal")
        for c in range(nc):
            m, p = get(r, c)
            ax = fig.add_axes([(lab_w + c * cell + gap) / W, y0,
                               (cell - 2 * gap) / W, rowh / H])
            ax.imshow(Image.open(f"{SRC}/{m}_{p}.png")); ax.set_axis_off()
            if r == 0:
                ax.set_title(clab[c], fontsize=5.4, pad=1.8, color="#374151")
    fig.savefig(out, dpi=DPI, facecolor="white")
    print("saved", out, f"{W}x{H:.2f} in")


grid(maps=["map_env2_303", "map_env3_125", "map_env4_061"],
     setnames=["Medium-T", "Heavy-T", "X-Heavy"],
     panels=["gt", "stitch", "sw"],
     labels=["ground truth", "no sliding window", "sliding window"],
     out="runs/figures/fusion_sw.png", bold=("sliding window",))

grid(maps=["map_env2_315", "map_env3_109", "map_env4_056"],
     setnames=["Medium-T", "Heavy-T", "X-Heavy"],
     panels=["gt", "bpa", "stitch", "sw", "fin"],
     labels=["ground truth", "BPA imaging", "stitched patches",
             "sliding window", "+ Graph Refiner"],
     out="runs/figures/pipeline_chain.png", bold=("+ Graph Refiner",))
