#!/bin/bash
# Shared settings for all stage scripts. Run every script from the repository root.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export PYTHONUNBUFFERED=1
PY=${PY:-python}
JOBS=${JOBS:-6}                  # maps processed in parallel by the CPU stages
MAPS_DIR=${MAPS_DIR:-data/maps}  # survey data
RUNS=${RUNS:-runs}               # everything the scripts write

# Named map sets from configs/maps.json. MAPS_OVERRIDE="map_a map_b" restricts any stage to a few maps.
maps() {
  if [ -n "${MAPS_OVERRIDE:-}" ]; then echo "$MAPS_OVERRIDE"; return; fi
  $PY -c "import json,sys; print(' '.join(json.load(open('configs/maps.json'))[sys.argv[1]]))" "$1"
}

# One configuration per perception backbone ("arm"): weights, how the survey field is built,
# and the matching Graph Refiner and Corruption Injector files.
arm_config() {
  ARM_STRIDE=4; ARM_ATTR=head; ARM_OCC_FROM=""; ARM_SW_EXTRA="--save-extra"
  ARM_COMPLETER=checkpoints/graph_refiner/completer.pt; ARM_LINKER=checkpoints/graph_refiner/linker.pt
  ARM_CORR=checkpoints/corruption_injector; ARM_RADIUS=field_win
  case "$1" in
    reconstructor)
      ARM_CKPT=checkpoints/reconstructor/patch_reconstructor.pt; ARM_SW=topo; ARM_SW_ARGS="" ;;
    reconstructor_thickness)   # same occupancy field, radius from the occupied cross section instead of the radius head
      ARM_CKPT=checkpoints/reconstructor/patch_reconstructor.pt; ARM_SW=topo; ARM_SW_ARGS=""
      ARM_OCC_FROM=reconstructor; ARM_ATTR=thickness; ARM_RADIUS=edge_median ;;
    reconstructor_stitch)      # per-patch stitching instead of the sliding window (window = stride = 16 traces)
      ARM_CKPT=checkpoints/reconstructor/patch_reconstructor.pt; ARM_SW=topo; ARM_SW_ARGS=""; ARM_STRIDE=16 ;;
    reconstructor_without_soilrand)
      ARM_CKPT=checkpoints/reconstructor/patch_reconstructor_without_soilrand.pt; ARM_SW=topo; ARM_SW_ARGS=""
      ARM_COMPLETER=checkpoints/graph_refiner/without_soilrand/completer.pt
      ARM_LINKER=checkpoints/graph_refiner/without_soilrand/linker.pt
      ARM_CORR=checkpoints/corruption_injector/without_soilrand ;;
    pr_inv)
      ARM_CKPT=checkpoints/reconstructor/pr_inv.pt; ARM_SW=topo; ARM_SW_ARGS="--backbone invnet_topo --feed cscan"
      ARM_COMPLETER=checkpoints/graph_refiner/inv/completer.pt; ARM_LINKER=checkpoints/graph_refiner/inv/linker.pt
      ARM_CORR=checkpoints/corruption_injector/inv ;;
    3dinvnet)
      ARM_CKPT=checkpoints/baselines/3dinvnet_cscan.pt; ARM_SW=vox; ARM_SW_ARGS=""
      ARM_COMPLETER=checkpoints/graph_refiner/inv3d/completer.pt; ARM_LINKER=checkpoints/graph_refiner/inv3d/linker.pt
      ARM_CORR=checkpoints/corruption_injector/inv3d; ARM_RADIUS=edge_median ;;
    *) echo "unknown arm: $1 (reconstructor | pr_inv | 3dinvnet | reconstructor_without_soilrand | reconstructor_stitch | reconstructor_thickness)"; exit 2 ;;
  esac
}

# Training-side and test-side sliding-window outputs live in separate folders.
split_of() {
  case "$1" in
    refiner_train|refiner_val|corruption_calib|corruption_calib_sw) echo train ;;
    *) echo test ;;
  esac
}

# Survey side length in metres.
map_m_of() { echo 4.0; }

# Refuse to run a training stage on a list that contains a test map.
guard_train_maps() {
  local bad
  bad=$(printf '%s\n' $1 | grep -E '^map_env[34]_|^map_env2_(3|4)[0-9][0-9]$|^map_shape' || true)
  [ -z "$bad" ] || { echo "!! refusing: test maps in a training list:"; printf '   %s\n' $bad | head; exit 3; }
}
