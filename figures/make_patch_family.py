"""Paper figure: patch-level comparison, rows = methods and columns = test patches.

Lays out the panels of figures/render_patch_panels.py at single-column width.

  python figures/make_patch_family.py [--full]
"""
import argparse, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
SRC = "runs/figures/patch_panels"
COLS = ["Medium-T", "Medium-T", "Heavy-T", "Heavy-T"]
# (row name used in the panel file names, label shown on the figure);
# graph rows come first, the brackets split after n_graph rows
FULL = [("Ground truth", "Ground truth"),
        ("Patch Reconstructor (ours)", "Patch\nRecon-\nstructor"), ("PR-Inv (ours)", "PR-Inv"),
        ("BPA (no learning)", "BPA imaging"),
        ("TransUNet3D", "TransUNet3D"), ("UNet3D", "UNet3D"), ("3DInvNet", "3DInvNet"),
        ("SwinUNETR", "SwinUNETR"), ("UNet2D", "UNet2D"), ("DMRF-UNet", "DMRF-UNet")]
SLIM = [FULL[i] for i in (0, 1, 2, 3, 4, 6, 9)]
GRAPHROWS = {"Ground truth", "Patch\nRecon-\nstructor", "PR-Inv"}
BOLD = {"Patch\nRecon-\nstructor", "PR-Inv"}

ap = argparse.ArgumentParser()
ap.add_argument("--full", action="store_true", help="10 rows x 4 columns (all baselines)")
ap.add_argument("--cols", default=None, help="comma-separated column indices; default 0,2,3 (slim) or 0,1,2,3 (full)")
ap.add_argument("--out", default=None)
a = ap.parse_args()
rows = FULL if a.full else SLIM
csel = [int(x) for x in a.cols.split(",")] if a.cols else ([0, 1, 2, 3] if a.full else [0, 2, 3])
ncol = len(csel)
out = a.out or ("runs/figures/patch_family_full.png" if a.full else "runs/figures/patch_family.png")


def fn(ci, name):
    return f"{SRC}/c{ci}_{name.replace(' ', '_').replace('(', '').replace(')', '')}.png"


ims = [[Image.open(fn(c, k)) for c in csel] for k, _ in rows]
cw, ch = ims[0][0].size
ar = ch / cw

W = 3.5                       # IEEE single column (inches)
LAB = 0.72                    # row label margin (inches)
TOP = 0.13                    # column title margin (inches)
GAP = 0.010
cell = (W - LAB) / ncol
rowh = cell * ar
H = len(rows) * rowh + TOP
fig = plt.figure(figsize=(W, H), dpi=600)

for ri, (key, disp) in enumerate(rows):
    y1 = 1 - (TOP + ri * rowh) / H
    y0 = y1 - rowh / H
    fig.text((LAB - 0.05) / W, (y0 + y1) / 2, disp, ha="right", va="center",
             fontsize=5.2, color="#111827",
             fontweight="bold" if disp in BOLD else "normal")
    for ci in range(ncol):
        x0 = (LAB + ci * cell) / W
        ax = fig.add_axes([x0 + GAP / W, y0, (cell - 2 * GAP) / W, rowh / H])
        ax.imshow(ims[ri][ci]); ax.set_axis_off()
        if ri == 0:
            ax.set_title(f"{COLS[csel[ci]]}", fontsize=5.2, pad=1.5, color="#374151")

# brackets on the left: methods that output a topology vs voxels
n_graph = sum(1 for k, d in rows if d in GRAPHROWS)
xl = (LAB - 0.50) / W
ytop = 1 - TOP / H
ysplit = 1 - (TOP + n_graph * rowh) / H
ybot = 1 - (TOP + len(rows) * rowh) / H
fig.lines.append(plt.Line2D([xl, xl], [ytop - 0.004, ysplit + 0.004], transform=fig.transFigure,
                            color="#2563eb", lw=1.1))
fig.lines.append(plt.Line2D([xl, xl], [ysplit - 0.004, ybot + 0.004], transform=fig.transFigure,
                            color="#9ca3af", lw=1.1))
fig.text(xl - 0.010, (ytop + ysplit) / 2, "topology", rotation=90, ha="right", va="center",
         fontsize=4.6, color="#2563eb")
fig.text(xl - 0.010, (ysplit + ybot) / 2, "voxels", rotation=90, ha="right", va="center",
         fontsize=4.6, color="#6b7280")

fig.savefig(out, dpi=600, facecolor="white")
print("saved", out, f"{W}x{H:.2f} in")
