#!/bin/bash
# Corruption Injector: learn what broken graphs from the Patch Reconstructor look like.
#   bash scripts/05_corruption.sh
# Steps (output in $RUNS/corruption/):
#   a) run the reconstructor on 6 000 training patches and align predicted and true pipes  -> capture/, pipe_dev.npz   (GPU)
#   b) train the 1D deviation diffusion model and the visibility head                       -> edge_diffusion.pt        (GPU)
#   c) calibrate break, bridge and false-edge statistics on 80 training surveys              -> params/                  (CPU)
#   d) confidence and ghost libraries on 123 calibration surveys                             -> conf_lib.npz, ghost_lib.npz (CPU)
# The released files used the reconstructor without soil randomization for a to c (CAPTURE_ARM) and the
# final reconstructor for d (LIB_ARM). Set CAPTURE_ARM=reconstructor to use one backbone throughout.
# Needs the sliding-window graphs of both arms on the training surveys:
#   bash scripts/02_sliding_window.sh $CAPTURE_ARM corruption_calib_sw
#   bash scripts/02_sliding_window.sh $LIB_ARM refiner_train
source "$(dirname "$0")/common.sh"
CAPTURE_ARM=${CAPTURE_ARM:-reconstructor_without_soilrand}; LIB_ARM=${LIB_ARM:-reconstructor}
arm_config $CAPTURE_ARM; CKPT=$ARM_CKPT
O=$RUNS/corruption; mkdir -p $O
SWC=$RUNS/sw/$CAPTURE_ARM/train; SWL=$RUNS/sw/$LIB_ARM/train
guard_train_maps "$(maps corruption_calib) $(maps corruption_calib_sw)"

echo "[a] capture ($CAPTURE_ARM)"
$PY -m topocognnet.reconstructor.engine.export_comparison --ckpt $CKPT \
  --splits configs/splits/corruption_capture.json --out $O/capture --t-crop 656
$PY -m topocognnet.corruption.align_pred --archive $O/capture --out $O/pipe_dev.npz
echo "[b] diffusion"
$PY -u -m topocognnet.corruption.edge_diffusion --npz $O/pipe_dev.npz --out $O/edge_diffusion.pt --epochs 400
echo "[c] survey-level calibration ($CAPTURE_ARM)"
T=$O/_swcal; rm -rf $T; mkdir -p $T/pred $T/ds
for M in $(maps corruption_calib_sw); do
  ln -sf "$REPO/$MAPS_DIR/$M" $T/ds/$M
  ln -sf "$REPO/$SWC/occ/${M}_skelgraph.json" $T/pred/$M.json
done
$PY -m topocognnet.corruption.sw_calibrate --pred $T/pred --dataset $T/ds --ckpt $O/edge_diffusion.pt \
  --out $O/params --calib-from 0 --fit-maps 10 --search
echo "[d] confidence and ghost libraries ($LIB_ARM)"
export CALIB_MAPS=$O/calib_maps.txt; printf '%s\n' $(maps corruption_calib) > $CALIB_MAPS
$PY -m topocognnet.corruption.conf_calibrate --skip-pool --sw $SWL/attr --occ $SWL/occ \
  --npz $O/conf_lib.npz --csv $O/conf_lib.csv
$PY -m topocognnet.corruption.ghost_calibrate --sw $SWL/attr --npz $O/ghost_lib.npz
echo "Corruption Injector -> $O"
