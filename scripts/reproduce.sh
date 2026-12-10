#!/bin/bash
# Reproduce the survey-level results of the paper with the released checkpoints (inference only).
#   bash scripts/reproduce.sh sw        # GPU: sliding-window fusion on every test survey
#   bash scripts/reproduce.sh refine    # CPU: Graph Refiner, rules only, Field Refiner, cluster and fit
#   bash scripts/reproduce.sh eval      # CPU: all scores -> $RUNS/RESULTS.md
#   bash scripts/reproduce.sh all       # the three steps in order
# Finished outputs are skipped, so every step can be resumed. SETS and ARMS narrow the run.
# The patch-level table is produced by scripts/08_eval_patches.sh.
source "$(dirname "$0")/common.sh"
STEP=${1:-all}
SETS=${SETS:-"medium_t heavy_t xheavy"}
ARMS=${ARMS:-"reconstructor pr_inv 3dinvnet reconstructor_without_soilrand"}

do_sw() {
  for A in $ARMS; do for S in $SETS; do bash scripts/02_sliding_window.sh $A $S; done; done
  for S in $SETS; do
    bash scripts/02_sliding_window.sh reconstructor_stitch $S
    bash scripts/02_sliding_window.sh reconstructor_thickness $S
  done
}
do_refine() {
  for A in $ARMS; do for S in $SETS; do bash scripts/03_refine.sh $A $S; done; done
  for S in $SETS; do
    RULES_ONLY=1 bash scripts/03_refine.sh reconstructor $S
    bash scripts/03_refine.sh reconstructor_thickness $S
    bash scripts/10_field_refiner.sh apply $S
    RAW=1 bash scripts/10_field_refiner.sh apply $S
    G=$RUNS/cfit/$S; mkdir -p $G
    $PY -m topocognnet.baselines.clusterfit --sw $RUNS/sw/reconstructor/test/attr --out $G --maps $(maps $S) \
      --eps 0.75 --min-samples 3 --inlier 0.02 --join 0.05 --conf-min 0 > $G.log 2>&1
  done
}
ev() { bash scripts/04_eval_maps.sh "$@" | tee -a $RUNS/RESULTS.txt; }
do_eval() {
  : > $RUNS/RESULTS.txt
  for A in $ARMS; do for S in $SETS; do
    ev $RUNS/sw/$A/test/attr $S ${A}_${S}_sw
    ev $RUNS/refine/$A/$S/final $S ${A}_${S}_refined
  done; done
  for S in $SETS; do
    ev $RUNS/refine/reconstructor/$S/2_linker $S reconstructor_${S}_learnedonly
    ev $RUNS/refine/reconstructor_rulesonly/$S/final $S reconstructor_${S}_rulesonly
    ev $RUNS/refine/reconstructor_thickness/$S/final $S reconstructor_thickness_${S}_refined
    ev $RUNS/sw/reconstructor_stitch/test/attr $S stitch_${S}
    ev $RUNS/refine/field/$S $S field_refiner_${S}
    ev $RUNS/refine/field_raw/$S $S field_raw_${S}
    ev $RUNS/cfit/$S $S clusterfit_${S}
    echo "EMPTY_AREA $S refined $($PY topocognnet/reconstructor/tools/empty_fa.py --graphs $RUNS/refine/reconstructor/$S/final \
      --suffix _swgraph.json --maps-root $MAPS_DIR --maps $(maps $S))" | tee -a $RUNS/RESULTS.txt
  done
  $PY - "$RUNS" <<'PYEOF' > $RUNS/RESULTS.md
import glob, json, os, sys
import numpy as np
runs = sys.argv[1]
print("| run | n | Quality | clDice | APLS | junction F1 |\n|---|---|---|---|---|---|")
for d in sorted(glob.glob(f"{runs}/eval/*/")):
    r = [next(iter(json.load(open(f)).values())) for f in sorted(glob.glob(d + "map_*.json"))]
    if not r:
        continue
    tp, fp, fn = np.array([x["junc"] for x in r]).sum(0)
    jf1 = 2 * tp / max(2 * tp + fp + fn, 1)
    m = lambda k: np.mean([x[k] for x in r])
    print(f"| {os.path.basename(d.rstrip('/'))} | {len(r)} | {m('quality'):.3f} | {m('cldice'):.3f} | {m('apls'):.3f} | {jf1:.3f} |")
PYEOF
  echo "-> $RUNS/RESULTS.md"
}
case $STEP in
  sw) do_sw ;; refine) do_refine ;; eval) do_eval ;;
  all) do_sw; do_refine; do_eval ;;
  *) echo "step: sw | refine | eval | all"; exit 2 ;;
esac
