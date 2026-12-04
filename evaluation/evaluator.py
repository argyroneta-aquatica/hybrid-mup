"""Validation evaluator: compute perplexity on held-out data."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from model.hybrid_lm import HybridLM
from training.amp import AMPContext
from utils.metrics import perplexity


@torch.no_grad()
def evaluate(
    model: HybridLM,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
    dtype: str = "bfloat16",
) -> dict[str, float]:
    """Evaluate model on a dataset, returning loss and perplexity."""
    model.eval()
    amp_ctx = AMPContext(dtype_str=dtype)

    total_loss = 0.0
    total_tokens = 0
    n_batches = 0

    for batch in dataloader:
        if max_batches is not None and n_batches >= max_batches:
            break

        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)

        with amp_ctx.autocast():
            result = model(input_ids, targets=targets)

        n_tokens = (targets != -1).sum().item()
        total_loss += result["loss"].item() * n_tokens
        total_tokens += n_tokens
        n_batches += 1

    avg_loss = total_loss / max(1, total_tokens)
    return {
        "loss": avg_loss,
        "perplexity": perplexity(avg_loss),
        "n_batches": n_batches,
        "n_tokens": total_tokens,
    }
