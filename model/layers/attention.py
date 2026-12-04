"""Grouped-query attention with RoPE."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.layers.rope import apply_rotary_emb


class GroupedQueryAttention(nn.Module):
    """Multi-head attention with optional grouped-query (GQA) support.

    When n_kv_heads < n_heads, KV heads are shared across query head groups.
    When n_kv_heads == n_heads, this is standard multi-head attention.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        attn_dropout: float = 0.0,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv_heads  # number of query heads per KV head

        self.wq = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.attn_dropout = nn.Dropout(attn_dropout) if attn_dropout > 0 else nn.Identity()

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Repeat KV heads to match query head count. (B, L, n_kv, D) -> (B, L, n_heads, D)"""
        if self.n_rep == 1:
            return x
        B, L, n_kv, D = x.shape
        return (
            x[:, :, :, None, :]
            .expand(B, L, n_kv, self.n_rep, D)
            .reshape(B, L, self.n_heads, D)
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, L, _ = x.shape

        q = self.wq(x).view(B, L, self.n_heads, self.head_dim)
        k = self.wk(x).view(B, L, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(B, L, self.n_kv_heads, self.head_dim)

        # Apply RoPE to Q and K (skip if freqs_cis is None, e.g. Nemotron-H)
        if freqs_cis is not None:
            q = apply_rotary_emb(q, freqs_cis)
            k = apply_rotary_emb(k, freqs_cis)

        # KV cache for inference
        if kv_cache is not None:
            cache_k, cache_v = kv_cache
            k = torch.cat([cache_k, k], dim=1)
            v = torch.cat([cache_v, v], dim=1)
        new_cache = (k, v)

        # Expand KV heads for GQA
        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        # (B, L, H, D) -> (B, H, L, D)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Scaled dot-product attention (uses Flash Attention / memory-efficient backend)
        dropout_p = self.attn_dropout.p if isinstance(self.attn_dropout, nn.Dropout) else 0.0
        if kv_cache is not None and mask is not None:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=dropout_p if self.training else 0.0,
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=(L > 1), dropout_p=dropout_p if self.training else 0.0,
            )
        out = out.transpose(1, 2).contiguous().view(B, L, -1)  # (B, L, H*D)
        return self.wo(out), new_cache
