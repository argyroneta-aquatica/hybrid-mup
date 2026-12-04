"""S4D block: FFT convolution SSM with gated output."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.blocks.base import SequenceBlock
from model.config import ModelConfig
from model.layers.rmsnorm import RMSNorm
from model.layers.ssm_kernel import S4DKernel


class S4Block(SequenceBlock):
    """S4D block with gated output, similar structure to Mamba but uses LTI SSM.

    Architecture: norm -> in_proj (expand 2x) -> [S4D kernel | gate] -> out_proj
    """

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = config.d_model
        self.d_inner = config.d_model * config.ssm_expand

        self.norm = RMSNorm(config.d_model)
        self.in_proj = nn.Linear(config.d_model, 2 * self.d_inner, bias=False)

        self.kernel = S4DKernel(
            d_inner=self.d_inner,
            d_state=config.ssm_d_state,
        )

        self.out_proj = nn.Linear(self.d_inner, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        inference_cache: dict | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        residual = x
        x = self.norm(x)

        xz = self.in_proj(x)
        x_main, z = xz.chunk(2, dim=-1)

        ssm_state = inference_cache.get("ssm_state") if inference_cache else None
        x_main, new_ssm_state = self.kernel(x_main, ssm_state)

        out = x_main * F.silu(z)
        out = self.out_proj(out)

        return residual + out, {"ssm_state": new_ssm_state}
