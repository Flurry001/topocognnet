#!/bin/bash
# Download the data from Hugging Face (Theratul/topocognnet-data) and unpack it into data/.
#   bash scripts/download_data.sh            # everything, about 50 GB
#   bash scripts/download_data.sh test       # the three test sets only, 16 GB
#   bash scripts/download_data.sh train      # training surveys and patches, 34 GB
# Needs the Hugging Face CLI (pip install huggingface_hub). Archives are kept in .hf_data/ and can be
# deleted afterwards.
set -e
cd "$(dirname "$0")/.."
REPO=Theratul/topocognnet-data
case ${1:-all} in
  test)  INC=(--include "maps/test/*.tar") ;;
  train) INC=(--include "maps/train/*.tar" --include "patches/*/*.tar") ;;
  all)   INC=(--include "*.tar") ;;
  *) echo "usage: bash scripts/download_data.sh [all|test|train]"; exit 2 ;;
esac
hf download $REPO --repo-type dataset "${INC[@]}" --local-dir .hf_data
find .hf_data -name "*.tar" | sort | while read -r f; do tar -xf "$f"; done
echo "unpacked: $(ls data/maps 2>/dev/null | wc -l) surveys, $(find data/patches -mindepth 2 -maxdepth 2 2>/dev/null | wc -l) patches"
