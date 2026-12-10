"""Patch Reconstructor model: shared backbone plus multi-task heads.

Input [B, C_in, D, H, W] float32; output is a dict of raw logits keyed by head name
(see heads.TaskHeads).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .backbone import make_backbone
from .heads import TaskHeads, activate


@dataclass
class MultiTaskUNetConfig:
    backbone:      str           = "basic_unet"
    in_channels:   int           = 1
    feat_dim:      int           = 32
    n_sem:         int           = 3
    n_node:        int           = 4
    n_mat:         int           = 8
    use_material:  bool          = True
    use_embedding: bool          = True      # strand embedding head E
    embedding_dim: int           = 8
    use_bpa:       bool          = False     # extra BPA input channel
    use_amplitude: bool          = False     # amplitude head A (BPA envelope target)
    v2_base:       int | None    = None      # v2 front-end width (default 48)
    v2_t_ch:       int | None    = None      # v2 time-encoder channels (default 96)
    v2_k:          int | None    = None      # oriented-conv kernel length (default 5)
    img_size:      tuple[int, int, int] = (48, 64, 64)
    features:      tuple[int, ...]      = (32, 32, 64, 128, 256, 32)
    # coupled_heads only. "off": plain TaskHeads (also used for checkpoints without this key);
    # "full": coarse pass conditions a refinement trunk; "trunk": trunk only (capacity control)
    coupled_heads: str           = "off"


class MultiTaskUNet(nn.Module):
    def __init__(self, cfg: MultiTaskUNetConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = make_backbone(
            cfg.backbone,
            in_channels=cfg.in_channels,
            feat_dim=cfg.feat_dim,
            img_size=cfg.img_size,
            features=cfg.features,
            use_bpa=cfg.use_bpa,
            v2_base=cfg.v2_base,
            v2_t_ch=cfg.v2_t_ch,
            v2_k=cfg.v2_k,
        )
        if getattr(cfg, "coupled_heads", "off") != "off":
            # two-pass heads; the final bank is still TaskHeads (see coupled_heads.py)
            from .coupled_heads import CoupledTaskHeads
            self.heads = CoupledTaskHeads(
                cfg.feat_dim, cfg.n_sem, cfg.n_node, cfg.n_mat,
                use_material=cfg.use_material,
                use_embedding=cfg.use_embedding,
                embedding_dim=cfg.embedding_dim,
                use_amplitude=cfg.use_amplitude,
                mode=cfg.coupled_heads,
            )
        else:
            self.heads = TaskHeads(
                feat_dim=cfg.feat_dim,
                n_sem=cfg.n_sem,
                n_node=cfg.n_node,
                n_mat=cfg.n_mat,
                use_material=cfg.use_material,
                use_embedding=cfg.use_embedding,
                embedding_dim=cfg.embedding_dim,
                use_amplitude=cfg.use_amplitude,
            )

    def forward(self, x: torch.Tensor, bpa: torch.Tensor | None = None
                ) -> dict[str, torch.Tensor]:
        f = self.backbone(x, bpa) if self.cfg.use_bpa else self.backbone(x)
        return self.heads(f)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass plus output activations."""
        self.eval()
        return activate(self.forward(x))
