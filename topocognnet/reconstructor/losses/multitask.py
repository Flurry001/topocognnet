"""Multi-task loss aggregation with uncertainty weighting (Kendall et al., 2018) or fixed weights.

Uncertainty mode: total = sum_k 0.5 * exp(-2 * log_sigma_k) * L_k + log_sigma_k.
Topology losses are switched on after a warmup.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class UncertaintyAggregator(nn.Module):
    def __init__(self, task_names: list[str],
                 *, manual_weights: dict[str, float] | None = None,
                 topo_warmup_epochs: int = 10,
                 topo_task_prefixes: tuple[str, ...] = ("cldice", "srec", "ph", "bm"),
                 use_uncertainty: bool = True):
        super().__init__()
        self.task_names = list(task_names)
        self.use_uncertainty = use_uncertainty
        self.log_sigma = nn.Parameter(torch.zeros(len(task_names)))
        # fixed per-task weights (default 1.0)
        manual = manual_weights or {}
        self.register_buffer(
            "manual",
            torch.tensor([float(manual.get(n, 1.0)) for n in task_names],
                         dtype=torch.float32),
        )
        self.topo_warmup_epochs = int(topo_warmup_epochs)
        self.topo_task_prefixes = tuple(topo_task_prefixes)

    def forward(self, losses: dict[str, torch.Tensor], *, epoch: int = 0
                ) -> tuple[torch.Tensor, dict[str, float]]:
        """Return (total_loss, per-task values); fixed weights when use_uncertainty is False."""
        total = losses.get(self.task_names[0]).new_zeros(())
        components: dict[str, float] = {}
        topo_on = epoch >= self.topo_warmup_epochs
        for i, name in enumerate(self.task_names):
            if name not in losses:
                continue
            L = losses[name]
            if any(name.startswith(pref) for pref in self.topo_task_prefixes) \
                    and not topo_on:
                components[name] = float(L.detach().cpu())
                continue
            if self.use_uncertainty:
                w = torch.exp(-2.0 * self.log_sigma[i])       # 1 / (2 sigma^2)
                contribution = 0.5 * w * L * self.manual[i] + self.log_sigma[i]
            else:
                contribution = self.manual[i] * L
            total = total + contribution
            components[name] = float(L.detach().cpu())
        components["__total__"] = float(total.detach().cpu())
        components["__log_sigma__"] = float(self.log_sigma.detach().mean().cpu())
        return total, components
