"""Causal 1D convolution layer with CUDA kernel support."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Try importing causal-conv1d CUDA kernel
try:
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update

    HAS_CUDA_CAUSAL_CONV1D = True
except ImportError:
    HAS_CUDA_CAUSAL_CONV1D = False


class CausalConv1d(nn.Module):
    """Causal 1D convolution: left-padded so output only depends on past + current.

    Uses causal-conv1d CUDA kernel when available and use_cuda=True.
    """

    def __init__(self, d_inner: int, d_conv: int = 4, use_cuda: bool = True):
        super().__init__()
        self.d_conv = d_conv
        self.use_cuda = use_cuda and HAS_CUDA_CAUSAL_CONV1D

        if use_cuda and not HAS_CUDA_CAUSAL_CONV1D:
            logger.info("causal-conv1d not available, falling back to PyTorch conv1d")

        self.conv = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=d_conv,
            groups=d_inner,
            padding=0,
            bias=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, D)
            conv_state: (B, D, d_conv-1) for incremental inference

        Returns:
            output: (B, L, D)
            new_conv_state: (B, D, d_conv-1)
        """
        # x: (B, L, D) -> (B, D, L)
        x_t = x.transpose(1, 2)

        if conv_state is not None and x_t.shape[2] == 1:
            # Incremental inference: single token
            if self.use_cuda and x.is_cuda:
                return self._step_cuda(x_t, conv_state)
            x_t = torch.cat([conv_state, x_t], dim=2)  # (B, D, d_conv)
            new_state = x_t[:, :, 1:]  # (B, D, d_conv-1)
            out = self.conv(x_t)  # (B, D, 1)
            return out.transpose(1, 2), new_state

        if self.use_cuda and x.is_cuda:
            return self._forward_cuda(x_t)

        # Training / prompt mode: full sequence (PyTorch fallback)
        x_padded = F.pad(x_t, (self.d_conv - 1, 0))  # left-pad
        out = self.conv(x_padded)  # (B, D, L)
        new_state = x_t[:, :, -(self.d_conv - 1):]  # last d_conv-1 positions
        return out.transpose(1, 2), new_state

    def _forward_cuda(
        self,
        x_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-sequence causal conv1d via CUDA kernel.

        Args:
            x_t: (B, D, L) — already transposed
        """
        # causal_conv1d_fn expects weight as (D, d_conv)
        weight = self.conv.weight.squeeze(1)  # (D, 1, d_conv) -> (D, d_conv)
        out = causal_conv1d_fn(
            x=x_t.contiguous(),
            weight=weight,
            bias=self.conv.bias,
            activation=None,
        )
        new_state = x_t[:, :, -(self.d_conv - 1):].contiguous()
        return out.transpose(1, 2), new_state

    def _step_cuda(
        self,
        x_t: torch.Tensor,
        conv_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step inference via CUDA kernel.

        Args:
            x_t: (B, D, 1)
            conv_state: (B, D, d_conv-1)
        """
        weight = self.conv.weight.squeeze(1)  # (D, d_conv)
        # causal_conv1d_update shifts conv_state in place and returns only the output, so it
        # gets a copy: the caller's cache stays as it was, as on the PyTorch path.
        new_state = conv_state.contiguous().clone()
        out = causal_conv1d_update(
            x=x_t.squeeze(2),  # (B, D)
            conv_state=new_state,
            weight=weight,
            bias=self.conv.bias,
            activation=None,
        )
        return out.unsqueeze(1), new_state  # (B, 1, D), (B, D, d_conv-1)
