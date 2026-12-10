"""3DInvNet baseline: the upstream MSFA U-Net wrapped as a dense pipe-occupancy predictor.

Upstream code (github.com/Qiqi-Dai/3DInvNet @ c0e173c) is not redistributed; fetch it with
``bash third_party/fetch_3dinvnet.sh``. BPA (1, 48, 64, 64) -> occupancy (1, 48, 64, 64), no padding.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

_UPSTREAM = Path(__file__).resolve().parents[3] / "third_party" / "3DInvNet" / \
    "workspace_Inverter" / "model"


def _load_upstream_invnet():
    """Import InvNetModel_ff from the unmodified upstream clone (its directory goes on sys.path)."""
    if not (_UPSTREAM / "InvNetModel_ff.py").is_file():
        raise FileNotFoundError(
            f"3DInvNet upstream code not found at {_UPSTREAM}. "
            "Run `bash third_party/fetch_3dinvnet.sh` first (it is not redistributed here).")
    if str(_UPSTREAM) not in sys.path:
        sys.path.insert(0, str(_UPSTREAM))
    from InvNetModel_ff import InvNetModel_ff  # noqa: E402  (upstream file, unmodified)
    return InvNetModel_ff


class InvNet3D(nn.Module):
    """3DInvNet MSFA U-Net; out_activation='none' returns the raw field, as in the paper."""

    def __init__(self, in_channels: int = 1, f_num=(8, 16, 32, 64, 128),
                 out_activation: str = "sigmoid"):
        super().__init__()
        InvNetModel_ff = _load_upstream_invnet()
        self.net = InvNetModel_ff(in_channels=in_channels, out_channels=1,
                                  f_num=list(f_num), n=3, sample=False)
        self.out_activation = out_activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        if self.out_activation == "sigmoid":
            y = torch.sigmoid(y)
        return y


if __name__ == "__main__":  # smoke test on the input shape
    m = InvNet3D()
    n_params = sum(p.numel() for p in m.parameters())
    x = torch.randn(2, 1, 48, 64, 64)
    with torch.no_grad():
        y = m(x)
    print(f"InvNet3D params={n_params/1e6:.2f}M  in={tuple(x.shape)} out={tuple(y.shape)}")
    assert y.shape == (2, 1, 48, 64, 64), y.shape
    print("smoke OK")
