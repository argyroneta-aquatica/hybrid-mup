"""Cosine warmup learning rate scheduler — μP-preserving version."""

from __future__ import annotations

import math

import torch


class CosineWarmupScheduler(torch.optim.lr_scheduler.LambdaLR):
    """Linear warmup followed by cosine decay, with the SAME scalar multiplier
    applied to every parameter group.

    Each group's effective LR is `group.base_lr * lambda(step)`, where
    `lambda(step)` ∈ [min_ratio, 1.0] is identical across groups. This
    preserves the per-group LR ratios (e.g. μP's `embedding base_lr` vs
    `hidden base_lr / d`) at every step, including the decay tail.

    `min_lr` is interpreted relative to the LARGEST `base_lr` across param
    groups (which under μP is the embedding's base_lr). Concretely:
        min_ratio = min_lr / max(base_lr_per_group)
        group_lr_at_end = group.base_lr * min_ratio

    Under naive μP with `embedding base_lr = 1.0` and `hidden base_lr = 1/d`:
        embedding ends at min_lr
        hidden    ends at min_lr / d        (μP ratios preserved)

    This matches the standard pattern used in nanoGPT-mup, Cerebras-GPT,
    and Lingle 2024 (arxiv 2404.05728), where the cosine schedule produces a
    single scalar that is then multiplied by each group's `lr_scale`.

    NOTE — historical behavior: a previous version of this scheduler computed
    `min_ratio = min_lr / group.base_lr` per group, causing every group to
    decay to the same absolute `min_lr`. That broke μP at the end of training
    (hidden groups were over-trained relative to μP's prescription). All
    pre-2026-04-25 results trained with this file used the broken behavior.
    The README's section on runs made with the earlier decay lists the affected
    results.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        max_steps: int,
        min_lr: float = 1e-5,
    ):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr

        base_lrs = [group["lr"] for group in optimizer.param_groups]
        max_base = max(base_lrs) if base_lrs else 0.0
        # Single scalar multiplier in [min_ratio, 1.0] applied to every group.
        self.min_ratio = (min_lr / max_base) if max_base > 0 else 0.0

        # Same lambda for every group.
        lambdas = [self._lr_lambda for _ in optimizer.param_groups]
        super().__init__(optimizer, lambdas)

    def _lr_lambda(self, step: int) -> float:
        if step < self.warmup_steps:
            return step / max(1, self.warmup_steps)
        if step >= self.max_steps:
            return self.min_ratio
        progress = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return self.min_ratio + (1.0 - self.min_ratio) * cosine_decay
