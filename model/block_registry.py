"""Block registry: maps pattern characters to block classes."""

from __future__ import annotations

from dataclasses import replace

from model.blocks.attn_block import AttentionBlock
from model.blocks.base import SequenceBlock
from model.blocks.ffn_block import FFNBlock
from model.blocks.gla_block import GLABlock
from model.blocks.hybrid_block import HybridBlock
from model.blocks.mamba_block import MambaBlock
from model.blocks.s4_block import S4Block
from model.blocks.transformer_block import TransformerBlock
from model.config import ModelConfig

BLOCK_REGISTRY: dict[str, type[SequenceBlock]] = {
    "T": TransformerBlock,
    "M": MambaBlock,
    "S": S4Block,
    "H": HybridBlock,
    "F": FFNBlock,
    "A": AttentionBlock,
    # G = Gated Linear Attention (fla). Module import is safe without fla (the
    # fla import is lazy in GLABlock.__init__); instantiating a 'G' block needs
    # flash-linear-attention, which the hybrid-mup image installs.
    "G": GLABlock,
}

# Mamba-2 block requires mamba_ssm — register lazily to avoid import errors
try:
    from model.blocks.mamba2_block import Mamba2Block
    BLOCK_REGISTRY["N"] = Mamba2Block  # N = Mamba-2 (Nemotron/SSD)
except ImportError:
    pass  # mamba_ssm not installed — N blocks unavailable


def build_blocks(config: ModelConfig) -> list[SequenceBlock]:
    """Instantiate sequence blocks according to config.layer_pattern.

    If config.ssm_expand_pattern is set, each layer gets its own ssm_expand
    value (for per-layer T:M ratio experiments).
    """
    blocks = []
    for idx, char in enumerate(config.layer_pattern):
        if char not in BLOCK_REGISTRY:
            raise ValueError(
                f"Unknown block type '{char}' at position {idx}. "
                f"Valid types: {list(BLOCK_REGISTRY.keys())}"
            )
        layer_config = config
        if config.ssm_expand_pattern is not None:
            layer_config = replace(config, ssm_expand=config.ssm_expand_pattern[idx])
        block_cls = BLOCK_REGISTRY[char]
        blocks.append(block_cls(layer_config, layer_idx=idx))
    return blocks
