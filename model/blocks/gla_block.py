"""Gated Linear Attention (GLA) block — wraps flash-linear-attention's GLA layer.

GLA (Yang et al., ICML 2024, arXiv:2312.06635) is a real-valued gated
linear-recurrent token mixer. It is used to test whether the naive-μP g/√v
transfer mechanism generalizes beyond Mamba to a *different* real-valued
linear-recurrent family. GLA is chosen over
Mamba-3/S4/S5/LRU because those are complex-valued and μP's real-valued init
rules do not apply.

Pre-norm + residual, matching the other SequenceBlocks. No RoPE / no mask: GLA
is causal by construction via its chunked kernel, so it uses the base
forward(x, inference_cache) signature and the HybridLM loop dispatches it like
Mamba/FFN (not through the freqs_cis/mask isinstance branch).

Requires flash-linear-attention (installed in the hybrid-mup image, see
container/README.md). The fla import is lazy so block_registry and the
config builders can be imported without fla present.

μP note: every learnable weight here is a real fan_in-scaled Linear matrix
(q/k/v/g/gk/o projections), plus one gk bias and a gated-RMSNorm gain. Under
naive μP the generic param-group classifier maps the Linear weights to the
hidden group (1/d LR, 1/√d init) and the bias + the *norm* gain to no-decay —
exactly the intended treatment (projections fan_in-scaled; gate values
bias-like). Verified in tests/test_gla_parameterization.py.
"""
from __future__ import annotations

import torch

from model.blocks.base import SequenceBlock
from model.config import ModelConfig
from model.layers.rmsnorm import RMSNorm


class GLABlock(SequenceBlock):
    """Pre-norm Gated-Linear-Attention block with a residual connection."""

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        try:
            from fla.layers import GatedLinearAttention
        except ImportError as e:  # pragma: no cover - depends on container
            raise ImportError(
                "GLABlock ('G') requires flash-linear-attention. Build/run with "
                "the hybrid-mup image (see container/README.md) or install the package."
            ) from e

        self.layer_idx = layer_idx
        self.norm = RMSNorm(config.d_model)
        # num_heads scales with width (WIDTH_TABLE keeps d_model/n_heads constant),
        # so GLA's per-head key/value dims are width-invariant — μP-consistent.
        self.gla = GatedLinearAttention(
            hidden_size=config.d_model,
            num_heads=config.n_heads,
            expand_k=config.gla_expand_k,
            expand_v=config.gla_expand_v,
            use_short_conv=False,   # keep the mixer pure (no conv), like our M/T blocks
            gate_fn="swish",
            fuse_norm=True,
            layer_idx=layer_idx,
        )

    def forward(
        self,
        x: torch.Tensor,
        inference_cache: dict | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        # Training / forward-analysis path only (coord-check + LR sweep). GLA's
        # recurrent-state cache for incremental decoding is not wired; the
        # experiments only train and measure.
        h = self.norm(x)
        out = self.gla(h)  # (o, attn_weights, past_key_values)
        o = out[0] if isinstance(out, (tuple, list)) else out
        return x + o, None
