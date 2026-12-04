"""Throughput and latency benchmarking."""

from __future__ import annotations

import time

import torch

from model.config import ModelConfig
from model.hybrid_lm import HybridLM


def benchmark_throughput(
    model: HybridLM,
    config: ModelConfig,
    batch_size: int = 8,
    seq_len: int = 2048,
    n_steps: int = 20,
    warmup_steps: int = 5,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Measure training throughput (tokens/sec)."""
    if device is None:
        device = next(model.parameters()).device
    model.train()

    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)

    # Warmup
    for _ in range(warmup_steps):
        result = model(input_ids, targets=targets)
        result["loss"].backward()
        model.zero_grad()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t_start = time.perf_counter()
    for _ in range(n_steps):
        result = model(input_ids, targets=targets)
        result["loss"].backward()
        model.zero_grad()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start

    total_tokens = batch_size * seq_len * n_steps
    return {
        "throughput_tok_per_sec": total_tokens / elapsed,
        "avg_step_ms": (elapsed / n_steps) * 1000,
        "total_time_s": elapsed,
    }


def benchmark_generation_latency(
    model: HybridLM,
    config: ModelConfig,
    prompt_len: int = 32,
    gen_tokens: int = 128,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Measure per-token generation latency."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    prompt = torch.randint(0, config.vocab_size, (1, prompt_len), device=device)

    # Prefill
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_prefill_start = time.perf_counter()

    with torch.no_grad():
        result = model(prompt)
    caches = result["caches"]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t_prefill_start

    # Decode tokens one at a time
    token = result["logits"][:, -1:, :].argmax(dim=-1)
    decode_times = []

    with torch.no_grad():
        for _ in range(gen_tokens):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            result = model(token, inference_caches=caches)
            caches = result["caches"]
            token = result["logits"][:, -1:, :].argmax(dim=-1)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            decode_times.append(time.perf_counter() - t0)

    avg_decode_ms = (sum(decode_times) / len(decode_times)) * 1000

    return {
        "prefill_ms": t_prefill * 1000,
        "avg_decode_ms": avg_decode_ms,
        "decode_tok_per_sec": 1000 / avg_decode_ms if avg_decode_ms > 0 else 0,
    }
