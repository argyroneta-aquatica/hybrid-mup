"""Activation recording via forward hooks for Phase 1 experiments.

ActivationRecorder installs hooks on a 2-block HybridLM to capture
activations at 6 measurement points without modifying the model's forward().
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn

from model.hybrid_lm import HybridLM


class ActivationRecorder:
    """Record activations at key measurement points in a 2-block model.

    Measurement points (for a 2-block model):
        0. after_embed     — output of token_embed
        1. block_0_pre_residual — block 0 output minus its input (branch contribution)
        2. block_0_output  — block 0 full output (= boundary between blocks)
        3. block_1_pre_residual — block 1 output minus its input
        4. block_1_output  — block 1 full output
        5. logits          — output of lm_head

    Uses register_forward_hook / register_forward_pre_hook to capture
    block inputs and outputs, computing pre_residual = output - input.
    """

    def __init__(self, model: HybridLM):
        self.model = model
        self.activations: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._hooks: list[torch.utils.hooks.RemovableHook] = []
        self._block_inputs: dict[int, torch.Tensor] = {}

    def install(self) -> None:
        """Install hooks on the model. Call before forward pass."""
        self.clear()

        # Hook on token_embed output
        self._hooks.append(
            self.model.token_embed.register_forward_hook(self._embed_hook)
        )

        # Hooks on each block
        for i, block in enumerate(self.model.blocks):
            # Pre-hook to capture block input
            self._hooks.append(
                block.register_forward_pre_hook(self._make_block_pre_hook(i))
            )
            # Post-hook to capture block output
            self._hooks.append(
                block.register_forward_hook(self._make_block_post_hook(i))
            )

        # Hook on lm_head output
        self._hooks.append(
            self.model.lm_head.register_forward_hook(self._lm_head_hook)
        )

    def remove(self) -> None:
        """Remove all installed hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._block_inputs.clear()

    def clear(self) -> None:
        """Clear recorded activations (keeps hooks installed)."""
        self.activations.clear()
        self._block_inputs.clear()

    def get_activations(self) -> OrderedDict[str, torch.Tensor]:
        """Return recorded activations as an ordered dict."""
        return self.activations

    # --- Hook implementations ---

    def _embed_hook(self, module: nn.Module, input: tuple, output: torch.Tensor) -> None:
        self.activations["after_embed"] = output.detach()

    def _make_block_pre_hook(self, block_idx: int):
        def hook(module: nn.Module, input: tuple) -> None:
            # input is a tuple; first element is x
            self._block_inputs[block_idx] = input[0].detach()
        return hook

    def _make_block_post_hook(self, block_idx: int):
        def hook(module: nn.Module, input: tuple, output) -> None:
            # output is (x, cache) tuple
            if isinstance(output, tuple):
                block_output = output[0].detach()
            else:
                block_output = output.detach()

            block_input = self._block_inputs[block_idx]
            pre_residual = block_output - block_input

            self.activations[f"block_{block_idx}_pre_residual"] = pre_residual
            self.activations[f"block_{block_idx}_output"] = block_output
        return hook

    def _lm_head_hook(self, module: nn.Module, input: tuple, output: torch.Tensor) -> None:
        self.activations["logits"] = output.detach()
