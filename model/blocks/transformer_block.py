"""Transformer block: Multi-head attention + SwiGLU FFN + RMSNorm."""

from __future__ import annotations

import torch

from model.blocks.base import SequenceBlock
from model.config import ModelConfig
from model.layers.attention import GroupedQueryAttention
from model.layers.ffn import SwiGLUFFN
from model.layers.rmsnorm import RMSNorm


class TransformerBlock(SequenceBlock):
    """Pre-norm Transformer block with GQA and SwiGLU FFN."""

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = GroupedQueryAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.effective_n_kv_heads,
            head_dim=config.head_dim,
            attn_dropout=config.attn_dropout,
            max_seq_len=config.max_seq_len,
        )
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = SwiGLUFFN(
            d_model=config.d_model,
            d_ffn=config.effective_d_ffn,
            dropout=config.dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        inference_cache: dict | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        # Attention with pre-norm and residual
        kv_cache = None
        if inference_cache is not None:
            kv_cache = inference_cache.get("kv_cache")

        h = self.attn_norm(x)
        attn_out, new_kv_cache = self.attn(h, freqs_cis, mask=mask, kv_cache=kv_cache)
        x = x + attn_out

        # FFN with pre-norm and residual
        x = x + self.ffn(self.ffn_norm(x))

        return x, {"kv_cache": new_kv_cache}
