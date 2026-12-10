#!/bin/bash
# Graph Refiner on the initial global graphs from 02: completion and linking (learned), then spur pruning,
# smoothing, radius consensus and closure (rules). CPU.
#   bash scripts/03_refine.sh <arm> <mapset> [completer.pt] [linker.pt]
#   RULES_ONLY=1 bash scripts/03_refine.sh reconstructor <mapset>   # the rules alone on the sliding-window graph
# Output: $RUNS/refine/<arm>/<mapset>/{1_completer,2_linker,3_spurs,5_smooth,6_radius,final}/
# 2_linker is the "learned modules only" result. GHOST=on adds an optional ghost-pruning rule (off in the paper).
source "$(dirname "$0")/common.sh"
ARM=${1:?arm}; SET=${2:?mapset}
arm_config "$ARM"
BEV=${3:-$ARM_COMPLETER}; LNK=${4:-$ARM_LINKER}
SPLIT=$(split_of "$SET"); MAPS=$(maps "$SET")
SW=$RUNS/sw/$ARM/$SPLIT
export SW_ATTR_DIR=$SW/attr SW_OCC_DIR=$SW/occ SW_EXTRA_DIR=$SW/extra
[ "$ARM_RADIUS" = field_win ] || export SW_EXTRA_DIR=/nonexistent     # arms without a radius head: new edges inherit radii
export TCN_MAP_M=$(map_m_of "$SET")
export CORR_CONF_LIB=$ARM_CORR/conf_lib.npz CORR_GHOST_LIB=$ARM_CORR/ghost_lib.npz
GLOB="map_*"

if [ "${RULES_ONLY:-0}" = 1 ]; then
  D=$RUNS/refine/${ARM}_rulesonly/$SET; L=$D/logs; IN=$D/0_input; mkdir -p $L $IN
  for M in $MAPS; do ln -sf "$REPO/$SW_ATTR_DIR/${M}_skelgraph.json" $IN/${M}_swgraph.json; done
  echo "[refine] rules only: arm=$ARM set=$SET maps=$(echo $MAPS | wc -w)"
else
  D=$RUNS/refine/$ARM/$SET; L=$D/logs; IN=$D/2_linker; mkdir -p $L
  echo "[refine] arm=$ARM set=$SET maps=$(echo $MAPS | wc -w) completer=$BEV linker=$LNK"
  echo "  completion";  mkdir -p $D/1_completer
  echo $MAPS | tr ' ' '\n' | xargs -P $JOBS -I{} $PY -m topocognnet.refiner.apply_bev \
    --attr --ckpt $BEV --sw $SW_ATTR_DIR --out $D/1_completer --maps {} >> $L/1.log 2>&1
  echo "  linking";     mkdir -p $D/2_linker
  echo $MAPS | tr ' ' '\n' | xargs -P $JOBS -I{} $PY -m topocognnet.refiner.apply_linkd \
    --graph-dir $D/1_completer --ckpt $LNK --bev-ckpt $BEV --track-extend \
    --sw $SW_ATTR_DIR --out $D/2_linker --maps {} >> $L/2.log 2>&1
fi
echo "  spur pruning"
$PY -m topocognnet.refiner.prune_spurs --in $IN --out $D/3_spurs --sw-dir $SW_ATTR_DIR \
  --maps "$GLOB" --dump-dropped > $L/3.log 2>&1
if [ "${GHOST:-off}" = on ]; then
  $PY -m topocognnet.refiner.prune_ghosts --in $D/3_spurs --out $D/4_ghosts --sw-dir $SW_ATTR_DIR \
    --maps "$GLOB" --dump-dropped > $L/4.log 2>&1
else
  rm -rf $D/4_ghosts; ln -s 3_spurs $D/4_ghosts
fi
echo "  smoothing"
$PY -m topocognnet.refiner.smooth_dir $D/4_ghosts $D/5_smooth "$GLOB" > $L/5.log 2>&1
echo "  radius consensus ($ARM_RADIUS)"
if [ "$ARM_RADIUS" = field_win ]; then RARGS="--mode field_win --win 1.0 --extra-dir $SW_EXTRA_DIR"; else RARGS="--mode edge_median"; fi
$PY -m topocognnet.refiner.consensus_radius apply --src $D/5_smooth --out $D/6_radius $RARGS --maps $MAPS > $L/6.log 2>&1
echo "  closure"
$PY -m topocognnet.refiner.close_topology --in $D/6_radius --out $D/final --sw-dir $SW_ATTR_DIR \
  --maps "$GLOB" --dump > $L/7.log 2>&1
echo "[refine] done: $(ls $D/final/*_swgraph.json 2>/dev/null | wc -l) maps in $D/final"
