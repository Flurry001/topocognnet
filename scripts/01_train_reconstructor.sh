#!/bin/bash
# Train the Patch Reconstructor (one A100, about 25 h for 90 epochs).
#   bash scripts/01_train_reconstructor.sh                          # main model: Light + Medium + soil-randomized Medium (17 771 patches)
#   bash scripts/01_train_reconstructor.sh pr_inv                   # PR-Inv (3DInvNet encoder, C-scan input), same data
#   bash scripts/01_train_reconstructor.sh without_soilrand         # Light + Medium only (14 600), used in the patch-level table
#   bash scripts/01_train_reconstructor.sh pr_inv_without_soilrand  # PR-Inv on Light + Medium only, patch-level table
#   bash scripts/01_train_reconstructor.sh heads S,L,J              # head ablation: train only the listed heads
# The last 40 entries of the training list are the validation set, so keep the split files in order.
source "$(dirname "$0")/common.sh"
VARIANT=${1:-reconstructor}
SR=configs/splits/patches_soilrand.json; NO=configs/splits/patches.json
case "$VARIANT" in
  reconstructor)           OUT=$RUNS/reconstructor;                    SP=$SR; ARGS="--backbone ascan_voxel_v2" ;;
  pr_inv)                  OUT=$RUNS/pr_inv;                           SP=$SR; ARGS="--backbone invnet_topo --use-bpa --bpa-source cscan" ;;
  without_soilrand)        OUT=$RUNS/reconstructor_without_soilrand;   SP=$NO; ARGS="--backbone ascan_voxel_v2" ;;
  pr_inv_without_soilrand) OUT=$RUNS/pr_inv_without_soilrand;          SP=$NO; ARGS="--backbone invnet_topo --use-bpa --bpa-source cscan" ;;
  heads)                   H=${2:?head list, e.g. S,L,J}
                           OUT=$RUNS/reconstructor_heads_$(echo $H | tr -d ','); SP=$SR; ARGS="--backbone ascan_voxel_v2 --heads $H" ;;
  *) echo "variant: reconstructor | pr_inv | without_soilrand | pr_inv_without_soilrand | heads <list>"; exit 2 ;;
esac
mkdir -p $OUT
[ -f $OUT/splits.json ] || cp $SP $OUT/splits.json   # the trainer reads the split stored in its run folder first
$PY -u -m topocognnet.reconstructor.engine.train \
  --splits-init $SP --tiers-root data/patches --out $OUT $ARGS \
  --no-augment --t-crop 656 --epochs 90 --batch-size 8 --feat-dim 32 --embedding-dim 8 \
  --lr 1e-4 --topo-warmup-epochs 5 --val-limit 40 --num-workers 4 --seed ${SEED:-0} 2>&1 | tee $OUT/train.log
echo "best checkpoint: $OUT/best.pt"
