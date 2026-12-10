#!/bin/bash
# Patch-level comparison (Table II of the paper): 1 000 held-out patches (500 Medium, 500 Heavy).
# Every model is trained on the same Light + Medium patches without soil randomization, and every graph
# is extracted from the occupancy field alone. GPU.
#   bash scripts/08_eval_patches.sh            # 8 shards one after another; SHARD=k runs shard k only
# Output: $RUNS/patch_eval/shard*/ and $RUNS/patch_eval/merged.md
source "$(dirname "$0")/common.sh"
O=$RUNS/patch_eval; mkdir -p $O
B=checkpoints/baselines; R=checkpoints/reconstructor
for s in ${SHARD:-0 1 2 3 4 5 6 7}; do
  $PY -m topocognnet.reconstructor.engine.eval_battery --splits configs/splits/eval1k.json --slice $s:8 --t-crop 656 \
    --model patch_reconstructor:$R/patch_reconstructor_without_soilrand.pt \
    --model pr_inv:$R/pr_inv_without_soilrand.pt:cscan \
    --occ-only patch_reconstructor,pr_inv \
    --vox 3dinvnet:$B/3dinvnet_cscan_without_soilrand.pt \
    --vox transunet3d:$B/transunet3d_cscan.pt --vox unet3d:$B/unet3d_cscan.pt --vox swinunetr:$B/swinunetr_cscan.pt \
    --vox unet2d:$B/unet2d_bscan.pt --vox dmrf_unet:$B/dmrf2d_bscan.pt \
    --out $O/shard$s > $O/shard$s.log 2>&1 && echo "shard $s done"
done
$PY topocognnet/reconstructor/tools/merge_battery.py $O --out $O/merged.md
cat $O/merged.md
