"""FFN-only block: feed-forward with RMSNorm and residual.

Used to represent standalone MLP layers in architectures like Nemotron-H,
where MLP layers are separate from attention layers (unlike Transformer
blocks where attention and FFN are paired).

Supports SwiGLU (default) and Squared ReLU (Nemotron-H) via config.ffn_type.
"""

from __future__ import annotations

import torch

from model.blocks.base import SequenceBlock
from model.config import ModelConfig
from model.layers.ffn import SwiGLUFFN, SquaredReLUFFN
from model.layers.rmsnorm import RMSNorm


class FFNBlock(SequenceBlock):
    """Pre-norm FFN block with residual connection."""

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.norm = RMSNorm(config.d_model)
        if config.ffn_type == "relu2":
            self.ffn = SquaredReLUFFN(
                d_model=config.d_model,
                d_ffn=config.effective_d_ffn,
                dropout=config.dropout,
            )
        else:
            self.ffn = SwiGLUFFN(
                d_model=config.d_model,
                d_ffn=config.effective_d_ffn,
                dropout=config.dropout,
            )

    def forward(
        self,
        x: torch.Tensor,
        inference_cache: dict | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        x = x + self.ffn(self.norm(x))
        return x, None
