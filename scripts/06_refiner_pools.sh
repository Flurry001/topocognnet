#!/bin/bash
# Graph Refiner training pool: broken/clean graph pairs made by the Corruption Injector from procedural
# networks. Sliding-window graphs of the 10 validation surveys are kept for model selection only. CPU.
#   bash scripts/06_refiner_pools.sh [arm]          # arm: reconstructor (default) | pr_inv | 3dinvnet | reconstructor_without_soilrand
# CORR_DIR (default checkpoints/corruption_injector) holds the diffusion model and calibrated parameters;
# the confidence and ghost libraries come from the arm (see scripts/common.sh).
# Output: $RUNS/refiner/<arm>/{pool_synth.pkl, survey_pairs.pkl, pool.pkl}
source "$(dirname "$0")/common.sh"
ARM=${1:-reconstructor}; arm_config $ARM
C=${CORR_DIR:-checkpoints/corruption_injector}; LIB=${CORR_DIR:-$ARM_CORR}
O=$RUNS/refiner/$ARM; mkdir -p $O
SW=$RUNS/sw/$ARM/train
guard_train_maps "$(maps refiner_train)"
export CORR_CKPT=$C/edge_diffusion.pt CORR_PARAMS=$C/params
export CORR_CONF_LIB=$LIB/conf_lib.npz CORR_GHOST_LIB=$LIB/ghost_lib.npz
export SURVEY_ENV2_MAX=160
$PY -m topocognnet.refiner.gen_cache_v2 --jobs 14 --out $O/pool_synth.pkl | tail -3
$PY -m topocognnet.refiner.build_survey_pool --sw $SW/attr --maps-root $MAPS_DIR --out $O/survey_pairs.pkl | tail -2
$PY -m topocognnet.refiner.mix_pools --synth $O/pool_synth.pkl --survey $O/survey_pairs.pkl \
  --oversample 0 --out $O/pool.pkl | tail -2
