#!/bin/bash
# Perception baselines: same Light + Medium split as the patch-level table, each with the input format
# of its original paper, 60 epochs, checkpoint chosen by Dice on a split of the training data. GPU.
#   bash scripts/09_train_baselines.sh [name ...]      # default: all of them
# 3dinvnet_cscan is the survey-level 3DInvNet arm and is trained with soil randomization.
# 3DInvNet needs: bash third_party/fetch_3dinvnet.sh
source "$(dirname "$0")/common.sh"
O=$RUNS/baselines; mkdir -p $O
SP=configs/splits/patches.json
for n in ${@:-unet3d_cscan swinunetr_cscan transunet3d_cscan 3dinvnet_cscan_without_soilrand 3dinvnet_cscan unet2d_bscan dmrf2d_bscan}; do
  case $n in
    unet3d_cscan|swinunetr_cscan|transunet3d_cscan)
      $PY -u topocognnet/baselines/vox_zoo/train.py --arch ${n%_cscan} --input cscan --splits $SP --epochs 60 --out $O/$n.pt ;;
    3dinvnet_cscan_without_soilrand)
      $PY -u topocognnet/baselines/vox_zoo/train.py --arch invnet3d --input cscan --splits $SP --epochs 60 --out $O/$n.pt ;;
    3dinvnet_cscan)
      $PY -u topocognnet/baselines/vox_zoo/train.py --arch invnet3d --input cscan --splits configs/splits/patches_soilrand.json \
        --epochs 60 --out $O/$n.pt ;;
    unet2d_bscan)
      $PY -u topocognnet/baselines/dmrf_unet/train.py --arch unet2d --splits $SP --epochs 60 --out $O/$n.pt ;;
    dmrf2d_bscan)
      $PY -u topocognnet/baselines/dmrf_unet/train.py --arch dmrf2d --splits $SP --epochs 60 --out $O/$n.pt ;;
    *) echo "unknown baseline $n"; exit 2 ;;
  esac > $O/$n.log 2>&1 && echo "$n done -> $O/$n.pt"
done
