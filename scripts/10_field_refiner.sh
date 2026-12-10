#!/bin/bash
# Field Refiner, the voxel-only control: same input and training pool as Graph Refiner, but a U-Net on the
# fused occupancy field instead of the graph.
#   bash scripts/10_field_refiner.sh calibrate               # CPU: field-level corruption statistics -> $RUNS/refiner/{favol.npy,fieldcfg.json}
#   bash scripts/10_field_refiner.sh train                   # GPU: -> $RUNS/refiner/field_refiner.pt
#   bash scripts/10_field_refiner.sh apply <mapset> [ckpt]   # CPU: -> $RUNS/refine/field/<mapset>/
#   RAW=1 bash scripts/10_field_refiner.sh apply <mapset>    # plan-view extraction without the U-Net
source "$(dirname "$0")/common.sh"
MODE=${1:?calibrate|train|apply}
OCC_TRAIN=$RUNS/sw/reconstructor/train/occ
R=$RUNS/refiner; mkdir -p $R
if [ "$MODE" = calibrate ]; then
  printf '%s\n' $(maps corruption_calib) > $R/calib_maps.txt
  # volumes of false-alarm blobs: occupied components more than 3 voxels away from any true pipe
  OCC=$OCC_TRAIN R=$R $PY - <<'PYEOF'
import os, numpy as np
from scipy.ndimage import binary_dilation, label
from topocognnet.refiner.field_calibrate import load_fused, gt_field
R = os.environ["R"]
maps = [l.strip() for l in open(f"{R}/calib_maps.txt") if l.strip()]
V = []
for M in maps[::max(len(maps) // 14, 1)][:14]:
    f = load_fused(os.environ["OCC"], M); out = ~binary_dilation(gt_field(M) > 0.5, iterations=3)
    lab, n = label((f > 0.5) & out)
    if n: V.append(np.bincount(lab.ravel())[1:])
V = np.concatenate(V); np.save(f"{R}/favol.npy", V.astype(np.int32))
print(f"favol N={len(V)} median={np.median(V):.0f}")
PYEOF
  OCC=$OCC_TRAIN R=$R CALIB_N=14 $PY - <<'PYEOF'
import os, sys
R = os.environ["R"]
sys.argv = ["x", "--occ", os.environ["OCC"], "--n", "14", "--rounds", "7",
            "--vol-lib", f"{R}/favol.npy", "--tune", f"{R}/fieldcfg.json"]
import topocognnet.refiner.field_calibrate as fc
fc.CALIB_MAPS = [l.strip() for l in open(f"{R}/calib_maps.txt") if l.strip()][::9][:14]
fc.main()
PYEOF
elif [ "$MODE" = train ]; then
  $PY -u -m topocognnet.refiner.train_field --pools ${POOL:-$R/reconstructor/pool.pkl} --epochs 12 --batch-size 2 --workers 3 \
    --sw-occ-dir $OCC_TRAIN --corr-cfg ${FIELDCFG:-checkpoints/field_refiner/fieldcfg.json} \
    --out $R/field_refiner.pt
else
  SET=${2:?mapset}; CK=${3:-checkpoints/field_refiner/field_refiner.pt}
  export TCN_MAP_M=$(map_m_of "$SET")
  if [ "${RAW:-0}" = 1 ]; then O=$RUNS/refine/field_raw/$SET; X=--raw; else O=$RUNS/refine/field/$SET; X=; fi
  mkdir -p $O
  maps "$SET" | tr ' ' '\n' | xargs -P $JOBS -I{} $PY -m topocognnet.refiner.apply_field $X \
    --ckpt $CK --occ $RUNS/sw/reconstructor/$(split_of "$SET")/occ --out $O --maps {} > $O.log 2>&1
  echo "Field Refiner: $(ls $O/*_swgraph.json | wc -l) maps -> $O"
fi
