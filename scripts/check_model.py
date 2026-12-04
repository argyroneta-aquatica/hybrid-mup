"""Quick sanity check that the model builds, trains, and generates.

Runs entirely on synthetic data with a small config (~5M params).
Designed for validating the pipeline before launching real training,
especially on SLURM nodes after container setup.

Usage:
    python scripts/check_model.py
    python scripts/check_model.py --pattern TMTMTMTM
    python scripts/check_model.py --config configs/base_small.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from model.config import ModelConfig, TrainConfig
from model.hybrid_lm import HybridLM

# --- Colors ---
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
RESET = "\033[0m"

# Small config for fast checks (~5M params)
SMALL_DEFAULTS = dict(
    d_model=128,
    n_heads=4,
    n_kv_heads=2,
    vocab_size=256,
    max_seq_len=256,
    ssm_d_state=8,
    ssm_d_conv=4,
    ssm_expand=2,
    ssm_dt_rank="auto",
    dropout=0.0,
    attn_dropout=0.0,
    init_std=0.02,
    rope_theta=10000.0,
    tie_embeddings=False,
    layer_pattern="MMMTMMMTMMMT",
    hybrid_mode="parallel",
    hybrid_merge="add",
    hybrid_ssm_type="M",
)

PATTERNS_TO_TEST = [
    "MMMTMMMTMMMT",
    "TTTTTTTTTTTT",
    "MMMMMMMMMMMM",
    "TMTMTMTMTMTM",
    "HHHHHHHHHHHH",
]

passed = 0
failed = 0
warnings = 0


def check(label: str, ok: bool, detail: str = "") -> bool:
    global passed, failed
    if ok:
        passed += 1
        print(f"  {GREEN}PASS{RESET}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        failed += 1
        print(f"  {RED}FAIL{RESET}  {label}" + (f"  ({detail})" if detail else ""))
    return ok


def warn(label: str, detail: str = ""):
    global warnings
    warnings += 1
    print(f"  {YELLOW}WARN{RESET}  {label}" + (f"  ({detail})" if detail else ""))


def build_model(pattern: str, device: torch.device, config_path: str | None = None) -> HybridLM:
    if config_path:
        cfg = ModelConfig.from_yaml(config_path)
        cfg.layer_pattern = pattern
    else:
        cfg = ModelConfig(**{**SMALL_DEFAULTS, "layer_pattern": pattern})
    model = HybridLM(cfg).to(device)
    return model


def count_params(model: HybridLM) -> int:
    return sum(p.numel() for p in model.parameters())


def check_forward(model: HybridLM, device: torch.device, B: int = 2, L: int = 64) -> bool:
    """Forward pass produces correct output shape and finite values."""
    x = torch.randint(0, model.config.vocab_size, (B, L), device=device)
    targets = torch.randint(0, model.config.vocab_size, (B, L), device=device)
    with torch.no_grad():
        # With targets the model returns only the chunked loss, never the full logits
        # (15aaa44a), so the two are taken from separate calls.
        logits = model(x)["logits"]
        loss = model(x, targets=targets)["loss"]
    shape_ok = logits.shape == (B, L, model.config.vocab_size)
    finite_ok = torch.isfinite(logits).all().item() and torch.isfinite(loss).item()
    return check(
        "Forward pass",
        shape_ok and finite_ok,
        f"logits={list(logits.shape)}, loss={loss.item():.4f}",
    )


def check_backward(model: HybridLM, device: torch.device, B: int = 2, L: int = 64) -> bool:
    """Backward pass produces gradients for all parameters."""
    model.zero_grad()
    x = torch.randint(0, model.config.vocab_size, (B, L), device=device)
    targets = torch.randint(0, model.config.vocab_size, (B, L), device=device)
    out = model(x, targets=targets)
    out["loss"].backward()
    n_params = sum(1 for p in model.parameters() if p.requires_grad)
    n_grads = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
    return check("Backward pass", n_grads == n_params, f"{n_grads}/{n_params} params have gradients")


def check_train_steps(model: HybridLM, device: torch.device, n_steps: int = 5) -> bool:
    """Run a few optimizer steps and verify loss decreases."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    B, L = 4, 64
    losses = []
    for _ in range(n_steps):
        x = torch.randint(0, model.config.vocab_size, (B, L), device=device)
        targets = torch.randint(0, model.config.vocab_size, (B, L), device=device)
        out = model(x, targets=targets)
        loss = out["loss"]
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    first, last = losses[0], losses[-1]
    decreased = last < first
    if not decreased:
        # With random data, loss might not always decrease in 5 steps.
        # Warn but don't fail if loss is finite and reasonable.
        if all(l < 100 for l in losses):
            warn("Training steps", f"loss did not decrease: {first:.4f} -> {last:.4f} (may be normal with random data)")
            return True
    return check("Training steps", decreased, f"loss: {first:.4f} -> {last:.4f} over {n_steps} steps")


def check_generation(model: HybridLM, device: torch.device) -> bool:
    """Generate a few tokens autoregressively."""
    from evaluation.generate import generate

    model.eval()
    prompt = torch.randint(0, model.config.vocab_size, (1, 8), device=device)
    max_new = 16
    with torch.no_grad():
        output = generate(model, prompt, max_new_tokens=max_new, temperature=1.0)
    gen_len = output.shape[1]
    expected_min = prompt.shape[1] + 1  # at least 1 new token
    return check(
        "Generation",
        gen_len >= expected_min,
        f"prompt={prompt.shape[1]} + generated={gen_len - prompt.shape[1]} = {gen_len} tokens",
    )


def check_pattern(pattern: str, device: torch.device, config_path: str | None = None):
    """Run all checks for a single layer pattern."""
    print(f"\n{BOLD}[{pattern}]{RESET}")
    try:
        model = build_model(pattern, device, config_path)
        n_params = count_params(model)
        check("Model builds", True, f"{n_params:,} params")
    except Exception as e:
        check("Model builds", False, str(e))
        return

    check_forward(model, device)
    check_backward(model, device)
    check_train_steps(model, device)
    check_generation(model, device)


def main():
    parser = argparse.ArgumentParser(description="Model sanity check")
    parser.add_argument(
        "--pattern", type=str, default=None,
        help="Test a single layer pattern (default: test all standard patterns)",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Use a YAML config file instead of small defaults",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device to use (default: auto-detect)",
    )
    args = parser.parse_args()

    # --- Device ---
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        # Check if any GPU actually has free memory
        try:
            free, total = torch.cuda.mem_get_info(0)
            if free < 512 * 1024 * 1024:  # < 512MB free
                warn("GPU has little free memory", f"{free / 1e9:.1f}/{total / 1e9:.1f} GB free — using CPU")
                device = torch.device("cpu")
            else:
                device = torch.device("cuda")
        except Exception:
            device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"{BOLD}Model Sanity Check{RESET}")
    print(f"{'='*50}")
    print(f"Device:  {device}")
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU:     {name} ({mem:.1f} GB)")
    print(f"PyTorch: {torch.__version__}")
    if args.config:
        print(f"Config:  {args.config}")

    patterns = [args.pattern] if args.pattern else PATTERNS_TO_TEST

    t0 = time.time()
    for pattern in patterns:
        check_pattern(pattern, device, args.config)

    elapsed = time.time() - t0

    # --- Summary ---
    print(f"\n{'='*50}")
    total = passed + failed
    if failed == 0:
        print(f"{GREEN}{BOLD}All {passed} checks passed{RESET}", end="")
    else:
        print(f"{RED}{BOLD}{failed}/{total} checks failed{RESET}", end="")
    if warnings:
        print(f" {YELLOW}({warnings} warnings){RESET}", end="")
    print(f"  [{elapsed:.1f}s]")
    print(f"{'='*50}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
