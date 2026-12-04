"""Hybrid block: combines attention and SSM in parallel or sequential mode."""

from __future__ import annotations

import torch
import torch.nn as nn

from model.blocks.base import SequenceBlock
from model.blocks.mamba_block import MambaBlock
from model.blocks.s4_block import S4Block
from model.blocks.transformer_block import TransformerBlock
from model.config import ModelConfig


class HybridBlock(SequenceBlock):
    """Parallel or sequential combination of a Transformer block and an SSM block.

    Parallel mode: both process input simultaneously, outputs are merged.
    Sequential mode: SSM first, then attention (or vice versa).
    """

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.mode = config.hybrid_mode
        self.merge = config.hybrid_merge

        self.attn_block = TransformerBlock(config, layer_idx)

        if config.hybrid_ssm_type == "S":
            self.ssm_block = S4Block(config, layer_idx)
        else:
            self.ssm_block = MambaBlock(config, layer_idx)

        if self.merge == "gate":
            self.gate = nn.Linear(config.d_model, config.d_model, bias=False)
        elif self.merge == "concat":
            self.proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        inference_cache: dict | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        attn_cache = None
        ssm_cache = None
        if inference_cache is not None:
            attn_cache = inference_cache.get("attn")
            ssm_cache = inference_cache.get("ssm")

        if self.mode == "parallel":
            attn_out, new_attn_cache = self.attn_block(x, freqs_cis, mask, attn_cache)
            ssm_out, new_ssm_cache = self.ssm_block(x, ssm_cache)
            out = self._merge(attn_out, ssm_out, x)
        elif self.mode == "sequential":
            ssm_out, new_ssm_cache = self.ssm_block(x, ssm_cache)
            attn_out, new_attn_cache = self.attn_block(ssm_out, freqs_cis, mask, attn_cache)
            out = attn_out
        else:
            raise ValueError(f"Unknown hybrid mode: {self.mode}")

        return out, {"attn": new_attn_cache, "ssm": new_ssm_cache}

    def _merge(
        self, attn_out: torch.Tensor, ssm_out: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        if self.merge == "add":
            # Both blocks already add residual, so average to avoid double-counting
            return (attn_out + ssm_out) / 2
        elif self.merge == "gate":
            alpha = torch.sigmoid(self.gate(x))
            return alpha * attn_out + (1 - alpha) * ssm_out
        elif self.merge == "concat":
            return self.proj(torch.cat([attn_out, ssm_out], dim=-1))
        else:
            raise ValueError(f"Unknown merge mode: {self.merge}")
