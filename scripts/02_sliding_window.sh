#!/bin/bash
# Sliding-window fusion over whole surveys, then the initial global graph with per-edge attributes
# (confidence, radius, number of observations). GPU.
#   bash scripts/02_sliding_window.sh <arm> <mapset>
#   arm   : reconstructor | pr_inv | 3dinvnet | reconstructor_without_soilrand | reconstructor_stitch | reconstructor_thickness
#   mapset: a name from configs/maps.json, e.g. refiner_train, medium_t, heavy_t, xheavy
# Output: $RUNS/sw/<arm>/<train|test>/{occ,extra,attr}/
source "$(dirname "$0")/common.sh"
ARM=${1:?arm}; SET=${2:?mapset}
arm_config "$ARM"
SPLIT=$(split_of "$SET"); MAPS=$(maps "$SET")
D=$RUNS/sw/$ARM/$SPLIT; OCC=$D/occ; EXTRA=$D/extra; ATTR=$D/attr
mkdir -p "$OCC" "$EXTRA" "$ATTR"
NGPU=${NGPU:-$($PY -c "import torch;print(max(torch.cuda.device_count(),1))")}
echo "[sw] arm=$ARM set=$SET ($(echo $MAPS | wc -w) maps) -> $D  gpus=$NGPU"

if [ -n "$ARM_OCC_FROM" ]; then        # reuse another arm's occupancy field, only the attributes differ
  SRC=$RUNS/sw/$ARM_OCC_FROM/$SPLIT/occ; [ -d $SRC ] || { echo "!! need $SRC first"; exit 2; }
  rm -rf $OCC; ln -s ../../$ARM_OCC_FROM/$SPLIT/occ $OCC
fi
run_topo() {   # Patch Reconstructor and PR-Inv: fuse all head fields, keep radius/centerline/junction fields
  M=$1; G=$2
  [ -f $OCC/${M}_skelgraph.json ] && { [ -z "$ARM_SW_EXTRA" ] || [ -f $EXTRA/${M}_topofield_extra.npz ]; } && return
  CUDA_VISIBLE_DEVICES=$G $PY -m topocognnet.reconstructor.engine.stitch_fields \
    --map $MAPS_DIR/$M --ckpt $ARM_CKPT $ARM_SW_ARGS \
    --out $OCC --t-crop 656 --stride $ARM_STRIDE --save-fields ${ARM_SW_EXTRA:+$ARM_SW_EXTRA $EXTRA} > $OCC/$M.log 2>&1 \
    || { echo "SW_FAIL $M"; return; }
  $PY topocognnet/reconstructor/tools/skel_from_field.py $OCC $M >> $OCC/$M.log 2>&1 || echo "SKEL_FAIL $M"
}
run_vox() {    # voxel-only baseline: occupancy field only
  M=$1; G=$2
  [ -f $OCC/${M}_3dinvnet_swocc.npz ] && return
  CUDA_VISIBLE_DEVICES=$G $PY -m topocognnet.reconstructor.engine.sw_vox \
    --map $MAPS_DIR/$M --ckpt $ARM_CKPT --name 3dinvnet --stride $ARM_STRIDE --out $OCC > $OCC/$M.log 2>&1 \
    || echo "SW_FAIL $M"
}
export -f run_topo run_vox; export PY OCC EXTRA ARM_CKPT ARM_SW_ARGS ARM_STRIDE ARM_SW_EXTRA MAPS_DIR
i=0
[ -n "$ARM_OCC_FROM" ] && MAPS_RUN="" || MAPS_RUN="$MAPS"
for M in $MAPS_RUN; do
  if [ "$ARM_SW" = topo ]; then run_topo $M $((i % NGPU)) & else run_vox $M $((i % NGPU)) & fi
  i=$((i + 1)); [ $((i % (2 * NGPU))) -eq 0 ] && wait
done; wait

# edge attributes (CPU)
if [ "$ARM_SW" != topo ]; then
  $PY topocognnet/reconstructor/tools/field_attr.py --occ $OCC --name 3dinvnet --out $ATTR $MAPS | tail -1
elif [ "$ARM_ATTR" = thickness ]; then
  $PY topocognnet/reconstructor/tools/field_attr.py --occ $OCC --name topofield --src $OCC --out $ATTR $MAPS | tail -1
else
  $PY topocognnet/reconstructor/tools/skel_attr.py attr --src $OCC --out $ATTR --extra $EXTRA $MAPS | tail -1
fi
echo "[sw] done: attr=$(ls $ATTR/*_skelgraph.json 2>/dev/null | wc -l) maps in $ATTR"
