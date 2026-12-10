#!/bin/bash
# 3DInvNet (Dai et al.) is used as a baseline and as the encoder of PR-Inv.
# The upstream repository carries no license file, so it is not redistributed here;
# this script clones the exact commit our experiments used.
set -euo pipefail
cd "$(dirname "$0")"
[ -d 3DInvNet/.git ] || git clone https://github.com/Qiqi-Dai/3DInvNet.git 3DInvNet
git -C 3DInvNet checkout -q c0e173c7f2a899ef0aaf738fa662526ccf477612
echo "3DInvNet @ $(git -C 3DInvNet rev-parse --short HEAD) -> $(pwd)/3DInvNet"
