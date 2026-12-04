"""Mamba-2 block: wraps mamba_ssm.Mamba2 in SequenceBlock interface."""

from __future__ import annotations

import torch
import torch.nn as nn

from model.blocks.base import SequenceBlock
from model.config import ModelConfig
from model.layers.rmsnorm import RMSNorm


class Mamba2Block(SequenceBlock):
    """Mamba-2 block using mamba_ssm.Mamba2 (SSD formulation).

    Architecture: norm -> Mamba2(in_proj, conv1d, SSM, norm, out_proj) -> residual
    The Mamba2 module handles gating, conv, and SSM internally.

    Parameters exposed for parameterization:
        in_proj.weight, out_proj.weight, conv1d.weight, conv1d.bias,
        norm.weight, dt_bias, A_log, D
    """

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = config.d_model
        self.d_inner = config.d_model * config.ssm_expand

        self.norm = RMSNorm(config.d_model)

        try:
            from mamba_ssm import Mamba2
        except ImportError:
            raise ImportError(
                "mamba_ssm is required for Mamba2Block. "
                "Use the hybrid-mup image or install mamba-ssm>=2.2.4."
            )

        # headdim must divide d_inner (= d_model * expand)
        headdim = 64
        if self.d_inner % headdim != 0:
            # Fall back to a divisor
            headdim = 32 if self.d_inner % 32 == 0 else 16

        self.mamba2 = Mamba2(
            d_model=config.d_model,
            d_state=config.ssm_d_state,
            d_conv=config.ssm_d_conv,
            expand=config.ssm_expand,
            headdim=headdim,
            ngroups=config.ssm_ngroups,
            layer_idx=layer_idx,
        )

    def forward(
        self,
        x: torch.Tensor,
        inference_cache: dict | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        residual = x
        x = self.norm(x)
        x = self.mamba2(x)
        return residual + x, None
