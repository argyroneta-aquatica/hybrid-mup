"""Attention-only block: GQA attention with RMSNorm and residual.

Used to represent standalone attention layers in architectures like Nemotron-H,
where attention layers are separate from FFN layers (unlike Transformer blocks
where attention and FFN are paired).
"""

from __future__ import annotations

import torch

from model.blocks.base import SequenceBlock
from model.config import ModelConfig
from model.layers.attention import GroupedQueryAttention
from model.layers.rmsnorm import RMSNorm


class AttentionBlock(SequenceBlock):
    """Pre-norm attention block with residual connection (no FFN).

    Supports optional RoPE disable (use_rope=False) for architectures
    like Nemotron-H that rely on SSM for positional information.
    """

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.use_rope = config.use_rope
        self.norm = RMSNorm(config.d_model)
        self.attn = GroupedQueryAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.effective_n_kv_heads,
            head_dim=config.head_dim,
            attn_dropout=config.attn_dropout,
            max_seq_len=config.max_seq_len,
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        inference_cache: dict | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        kv_cache = None
        if inference_cache is not None:
            kv_cache = inference_cache.get("kv_cache")

        h = self.norm(x)
        # Pass None for freqs_cis when RoPE is disabled
        rope = freqs_cis if self.use_rope else None
        attn_out, new_kv_cache = self.attn(h, rope, mask=mask, kv_cache=kv_cache)
        x = x + attn_out

        return x, {"kv_cache": new_kv_cache}
