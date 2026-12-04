"""Mamba block: Causal conv1d + selective scan (S6) with gated output."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.blocks.base import SequenceBlock
from model.config import ModelConfig
from model.layers.conv1d import CausalConv1d
from model.layers.rmsnorm import RMSNorm
from model.layers.selective_scan import SelectiveScan


class MambaBlock(SequenceBlock):
    """Mamba block with input projection, causal conv, selective scan, and gated output.

    Architecture: norm -> in_proj (expand 2x) -> [conv1d + SiLU + SSM | gate] -> out_proj
    """

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = config.d_model
        self.d_inner = config.d_model * config.ssm_expand

        self.norm = RMSNorm(config.d_model)

        # Input projection: d_model -> 2 * d_inner (for x and gate)
        self.in_proj = nn.Linear(config.d_model, 2 * self.d_inner, bias=False)

        use_cuda = getattr(config, "use_cuda_kernels", True)
        self.conv = CausalConv1d(self.d_inner, config.ssm_d_conv, use_cuda=use_cuda)
        self.ssm = SelectiveScan(
            d_inner=self.d_inner,
            d_state=config.ssm_d_state,
            dt_rank=config.effective_dt_rank,
            split_projections=config.ssm_split_projections,
            use_cuda=use_cuda,
            true_zoh=getattr(config, "ssm_true_zoh", False),
        )

        self.out_proj = nn.Linear(self.d_inner, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        inference_cache: dict | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        residual = x
        x = self.norm(x)

        # Project and split into main path and gate
        xz = self.in_proj(x)
        x_main, z = xz.chunk(2, dim=-1)  # each (B, L, d_inner)

        # Conv + activation
        conv_state = inference_cache.get("conv_state") if inference_cache else None
        x_main, new_conv_state = self.conv(x_main, conv_state)
        x_main = F.silu(x_main)

        # Selective scan
        ssm_state = inference_cache.get("ssm_state") if inference_cache else None
        x_main, new_ssm_state = self.ssm(x_main, ssm_state)

        # Gated output
        out = x_main * F.silu(z)
        out = self.out_proj(out)

        return residual + out, {"conv_state": new_conv_state, "ssm_state": new_ssm_state}
