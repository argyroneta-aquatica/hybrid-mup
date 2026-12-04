"""Training metrics: perplexity, accuracy."""

from __future__ import annotations

import math

import torch


def perplexity(loss: float) -> float:
    """Compute perplexity from cross-entropy loss."""
    return math.exp(min(loss, 100.0))  # clamp to avoid overflow


def token_accuracy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -1) -> float:
    """Compute top-1 token prediction accuracy."""
    preds = logits.argmax(dim=-1)
    mask = targets != ignore_index
    if mask.sum() == 0:
        return 0.0
    correct = (preds[mask] == targets[mask]).float().mean()
    return correct.item()
