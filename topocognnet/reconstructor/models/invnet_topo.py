"""PR-Inv backbone: the 3DInvNet MSFA U-Net trunk on the BPA volume, plus a neck.

The output has the same interface as the other Patch Reconstructor backbones and feeds the
same task heads; only the input representation (BPA image instead of raw A-scans) differs.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .tubular_blocks import _ResBlock


# The three blocks below (pub, down, up) are copied verbatim from InvNetModel_ff.py in
# github.com/Qiqi-Dai/3DInvNet (commit c0e173c, workspace_Inverter/model/). The upstream
# repository has no license file; the source is credited here.
# pub = MSFA basic block: three 3x3x3 Conv+BN+ReLU layers, outputs concatenated (3*out channels).
class pub(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(pub, self).__init__()
        self.conv_layer1 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(True))
        self.conv_layer2 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(True))
        self.conv_layer3 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(True))

    def forward(self, x):
        c1 = self.conv_layer1(x)
        c2 = self.conv_layer2(c1)
        c3 = self.conv_layer3(c2)
        return torch.cat((c1, c2, c3), dim=1)


class down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(down, self).__init__()
        self.pub = pub(in_channels, out_channels)
        self.pool = nn.MaxPool3d(2, stride=2)

    def forward(self, x):
        x = self.pub(x)
        return x, self.pool(x)


class up(nn.Module):
    def __init__(self, in_channels, out_channels, sample=False):
        super(up, self).__init__()
        if sample:
            self.sample = nn.Upsample(scale_factor=2, mode='nearest')
        else:
            self.sample = nn.ConvTranspose3d(in_channels, out_channels, 2, stride=2)
        self.pub = pub(in_channels // 2 + out_channels, out_channels)

    def forward(self, x, x1):
        x = self.sample(x)
        x = torch.cat((x, x1), dim=1)
        x = self.pub(x)
        return x
# End of the code copied from 3DInvNet.


class InvNetTopoBackbone(nn.Module):
    """MSFA U-Net trunk (without con_last) and an oriented-conv neck: bpa -> feat_dim features."""

    def __init__(self, feat_dim: int = 32,
                 f_num: tuple[int, ...] = (8, 16, 32, 64, 128),
                 neck_k: int = 5,
                 init_ckpt: str | Path | None = None):
        super().__init__()
        n = 3   # each pub block outputs 3*out channels
        # submodule names match upstream so init_ckpt can load the trunk by key
        self.down1 = down(1, f_num[0])
        self.down2 = down(f_num[0] * n, f_num[1])
        self.down3 = down(f_num[1] * n, f_num[2])
        self.down4 = down(f_num[2] * n, f_num[3])
        self.bridge = pub(f_num[3] * n, f_num[4])
        self.up4 = up(f_num[4] * n, f_num[3])
        self.up3 = up(f_num[3] * n, f_num[2])
        self.up2 = up(f_num[2] * n, f_num[1])
        self.up1 = up(f_num[1] * n, f_num[0])
        # Upstream ends with con_last = Conv3d(24, 1, 1); features are taken before it
        # and the 24 channels are projected to feat_dim by the neck.
        self.neck = _ResBlock(f_num[0] * n, feat_dim, k=neck_k)
        if init_ckpt is not None:
            self._load_trunk(init_ckpt)

    def _load_trunk(self, ckpt_path: str | Path) -> None:
        """Optional warm start of the trunk from a 3DInvNet checkpoint (off by default)."""
        # Keys "net.*" lose the prefix, net.con_last.* is dropped, the neck stays random.
        # Do not pass such a checkpoint to --init-from: the keys differ and every tensor
        # would be skipped silently.
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd) if isinstance(sd, dict) else sd
        trunk = {k[len("net."):]: v for k, v in sd.items()
                 if k.startswith("net.") and not k.startswith("net.con_last")}
        missing, unexpected = self.load_state_dict(trunk, strict=False)
        bad_missing = [k for k in missing if not k.startswith("neck.")]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"invnet_topo trunk init mismatch: missing(non-neck)={bad_missing[:5]} "
                f"unexpected={list(unexpected)[:5]}")
        print(f"[invnet_topo] trunk init from {ckpt_path}: loaded={len(trunk)} "
              f"neck_random={len(missing)}")

    def forward(self, x: torch.Tensor, bpa: torch.Tensor | None = None
                ) -> torch.Tensor:
        # x (A-scans) is accepted and ignored. bpa comes from dense/bpa.npy, already in
        # [0, 1]; do not normalize it again.
        if bpa is None:
            raise ValueError(
                "invnet_topo reads only the BPA volume; enable --use-bpa so the dataset "
                "loads dense/bpa.npy and passes it as the second argument (A-scans are ignored)")
        if bpa.dim() != 5 or bpa.shape[2:] != (48, 64, 64):
            raise ValueError(
                f"invnet_topo expects bpa (B, 1, 48, 64, 64), got {tuple(bpa.shape)}")
        x1, h = self.down1(bpa)
        x2, h = self.down2(h)
        x3, h = self.down3(h)
        x4, h = self.down4(h)
        h = self.bridge(h)
        h = self.up4(h, x4)
        h = self.up3(h, x3)
        h = self.up2(h, x2)
        h = self.up1(h, x1)          # (B, 24, 48, 64, 64)
        return self.neck(h)          # (B, feat_dim, 48, 64, 64)
