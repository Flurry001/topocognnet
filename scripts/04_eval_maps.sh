#!/bin/bash
# Survey-level scores: Quality@3cm, correctness, completeness, clDice, APLS, junction F1. CPU only
# (skeletonization dominates the run time).
#   bash scripts/04_eval_maps.sh <graph_dir> <mapset> [tag]
#   graph_dir holds <map>_swgraph.json; a sliding-window attr folder also works (its _skelgraph files are used).
# Output: $RUNS/eval/<tag>/<map>.json, and one summary line on stdout.
source "$(dirname "$0")/common.sh"
G=${1:?graph_dir}; SET=${2:?mapset}; TAG=${3:-$(basename $(dirname $G))_$(basename $G)}
MAPS=$(maps "$SET"); export TCN_MAP_M=$(map_m_of "$SET")
OUT=$RUNS/eval/$TAG; mkdir -p $OUT
if ! ls $G/*_swgraph.json >/dev/null 2>&1; then
  V=$OUT/_input; mkdir -p $V
  for M in $MAPS; do ln -sf "$REPO/$G/${M}_skelgraph.json" $V/${M}_swgraph.json; done; G=$V
fi
echo $MAPS | tr ' ' '\n' | xargs -P $JOBS -I{} $PY -m topocognnet.reconstructor.engine.map_battery \
  --map {} --sw $G --out $OUT --maps-root $MAPS_DIR > $OUT.log 2>&1
printf '%-44s ' "$TAG"; $PY -m topocognnet.refiner.tools.summ $OUT --pattern "map_*"
