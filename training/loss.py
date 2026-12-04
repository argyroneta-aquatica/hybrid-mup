"""Loss functions for language modeling."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LMLoss(nn.Module):
    """Cross-entropy loss with optional label smoothing."""

    def __init__(self, label_smoothing: float = 0.0, ignore_index: int = -1):
        super().__init__()
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, L, V) or (B*L, V)
            targets: (B, L) or (B*L,)
        """
        if logits.dim() == 3:
            logits = logits.view(-1, logits.size(-1))
        if targets.dim() == 2:
            targets = targets.view(-1)

        return F.cross_entropy(
            logits,
            targets,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )
