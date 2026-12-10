#!/bin/bash
# Train the two learned stages of Graph Refiner from scratch on the pool from 06. GPU.
#   bash scripts/07_train_refiner.sh [arm]          # arm: reconstructor (default) | pr_inv | 3dinvnet | reconstructor_without_soilrand
# Completer (BEV U-Net): 16 epochs, then 6 epochs of gap-masking pretraining and 12 epochs of training.
# Linker (endpoint-pairing transformer): 20 epochs on the frozen Completer features.
# Output: $RUNS/refiner/<arm>/{completer_init.pt, completer.pt, linker.pt}
source "$(dirname "$0")/common.sh"
ARM=${1:-reconstructor}; arm_config $ARM
LIB=${CORR_DIR:-$ARM_CORR}
O=$RUNS/refiner/$ARM; POOL=$O/pool.pkl
[ -f $POOL ] || { echo "!! run scripts/06_refiner_pools.sh $ARM first"; exit 2; }
export SW_OCC_DIR=$RUNS/sw/$ARM/train/occ          # occupancy channel of the validation pairs
export CORR_CONF_LIB=$LIB/conf_lib.npz CORR_GHOST_LIB=$LIB/ghost_lib.npz
$PY -u -m topocognnet.refiner.train_bev --pools $POOL --epochs 16 --batch-size 4 --workers 3 \
  --attr --preserve 2.0 --del-cw 2.0 --out $O/completer_init.pt 2>&1 | tee $O/completer_init.log
GAP_W_PRE=30 $PY -u -m topocognnet.refiner.train_bev --pools $POOL --batch-size 4 --workers 3 \
  --attr --preserve 2.0 --del-cw 2.0 --init $O/completer_init.pt \
  --mask-pretrain 6 --gap-focus 0 --epochs 12 --out $O/completer.pt 2>&1 | tee $O/completer.log
$PY -u -m topocognnet.refiner.train_linkd --pools $POOL --bev-ckpt $O/completer.pt \
  --epochs 20 --batch-size 4 --workers 3 --out $O/linker.pt 2>&1 | tee $O/linker.log
