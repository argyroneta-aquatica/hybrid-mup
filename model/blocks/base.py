"""Abstract base class for all sequence blocks."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class SequenceBlock(ABC, nn.Module):
    """Unified interface for Transformer, Mamba, S4D, and Hybrid blocks.

    All blocks accept (B, L, D) input and return (B, L, D) output,
    plus an optional inference cache dict.
    """

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        inference_cache: dict | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        """
        Args:
            x: Input tensor of shape (B, L, D).
            inference_cache: Optional dict for incremental decoding state.
                Each block type manages its own cache format:
                - Transformer: KV cache
                - Mamba: SSM recurrent state + conv state
                - S4D: SSM recurrent state
                - Hybrid: combined cache of sub-blocks

        Returns:
            Tuple of (output tensor (B, L, D), updated cache dict or None).
        """
        ...
