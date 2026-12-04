"""Autoregressive text generation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from model.hybrid_lm import HybridLM


@torch.no_grad()
def generate(
    model: HybridLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Generate tokens autoregressively.

    Args:
        model: The language model.
        prompt_ids: (1, L) tensor of prompt token IDs.
        max_new_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature. 0 = greedy.
        top_k: If set, only sample from top-k logits.
        top_p: If set, nucleus sampling threshold.
        eos_id: If set, stop generation at this token.

    Returns:
        (1, L + generated) tensor of all token IDs.
    """
    model.eval()
    device = prompt_ids.device

    # Process prompt
    result = model(prompt_ids)
    caches = result["caches"]
    generated = prompt_ids.clone()

    for _ in range(max_new_tokens):
        # Get logits for last position
        logits = result["logits"][:, -1, :]  # (1, V)

        # Apply temperature
        if temperature > 0:
            logits = logits / temperature
        else:
            # Greedy: just take argmax
            next_token = logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if eos_id is not None and next_token.item() == eos_id:
                break
            result = model(next_token, inference_caches=caches)
            caches = result["caches"]
            continue

        # Top-k filtering
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        # Top-p (nucleus) filtering
        if top_p is not None:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            # Remove tokens with cumulative probability above threshold
            sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
            sorted_logits[sorted_mask] = float("-inf")
            logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

        # Sample
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        generated = torch.cat([generated, next_token], dim=1)

        if eos_id is not None and next_token.item() == eos_id:
            break

        # Forward with cache
        result = model(next_token, inference_caches=caches)
        caches = result["caches"]

    return generated
