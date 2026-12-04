"""Appendix A: Internal T:M ratio and width transfer in hybrid blocks.

Arm 1 — Uniform T:M ratio: all H blocks share the same ssm_expand.
Arm 2 — Heterogeneous T:M ratio: per-layer ssm_expand via ssm_expand_pattern.

Usage:
    # Arm 1: uniform expand
    python scripts/appendix_a/run.py arm1 --expand 1 --width 512 --scheme mup_naive --lr 1.0 --data-dir data/wikitext2

    # Arm 2: heterogeneous expand
    python scripts/appendix_a/run.py arm2 --pattern alt --width 512 --scheme mup_naive --lr 1.0 --data-dir data/wikitext2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
from torch.utils.data import DataLoader

from model.hybrid_lm import HybridLM
from data.collator import TokenCollator
from data.dataset import TokenDataset
from parameterization.config_builder import (
    build_phase2b_model_config,
    WIDTH_TABLE,
)
from parameterization.schemes import apply_parameterization, build_param_groups
from training.scheduler import CosineWarmupScheduler
from utils.seed import set_seed

ARCH = "MHMH"
DEPTH = 16
WIDTHS = (256, 512, 1024)
SCHEMES = ("sp", "mup_naive")
LRS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)

# Arm 1: uniform expand values
ARM1_EXPANDS = (1, 2, 4)

# Arm 2: heterogeneous expand patterns for MHMH at depth=16
# MHMH repeats "MH" 8 times: M H M H M H M H M H M H M H M H
# Positions 0,2,4,...,14 = standalone M blocks (use global ssm_expand=2)
# Positions 1,3,5,...,15 = H blocks (use per-layer expand)
#
# Pattern values below specify the ssm_expand for each of the 16 layers.
# M blocks keep expand=2; H block expand varies by pattern.
ARM2_PATTERNS: dict[str, list[int]] = {
    # Alternating: H blocks alternate between expand=1 and expand=4
    "alt": [2, 1, 2, 4, 2, 1, 2, 4, 2, 1, 2, 4, 2, 1, 2, 4],
    # Taper: H blocks go from T-dominant (expand=1) to balanced (expand=4)
    "taper": [2, 1, 2, 1, 2, 1, 2, 2, 2, 2, 2, 2, 2, 4, 2, 4],
    # Reverse: H blocks go from balanced (expand=4) to T-dominant (expand=1)
    "reverse": [2, 4, 2, 4, 2, 4, 2, 2, 2, 2, 2, 2, 2, 1, 2, 1],
}


def build_model(width, scheme, ssm_expand, ssm_expand_pattern, vocab_size, device):
    """Build MHMH model with optional per-layer expand."""
    use_split = scheme in ("mup_blockwise", "mup_blockwise_faithful")
    config = build_phase2b_model_config(
        arch=ARCH, depth=DEPTH, width=width, vocab_size=vocab_size,
        depth_scaling=False, hybrid_mode="parallel", hybrid_merge="add",
        ssm_split_projections=use_split,
    )
    # Override ssm_expand for Arm 1 (uniform) or Arm 2 (per-layer)
    if ssm_expand_pattern is not None:
        object.__setattr__(config, "ssm_expand_pattern", ssm_expand_pattern)
    if ssm_expand != 2:
        object.__setattr__(config, "ssm_expand", ssm_expand)

    model = HybridLM(config).to(device)
    apply_parameterization(model, scheme, config)
    n_params = sum(p.numel() for p in model.parameters())
    return model, config, n_params


def detect_spikes(losses, threshold=3.0):
    if len(losses) < 10:
        return 0, []
    import numpy as np
    spike_steps = []
    window = 10
    for i in range(window, len(losses)):
        recent = losses[max(0, i - window):i]
        mean = np.mean(recent)
        std = np.std(recent)
        if std > 0 and (losses[i] - mean) > threshold * std:
            spike_steps.append(i)
    return len(spike_steps), spike_steps


def run_train(args, arm_tag):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = 50257

    # Determine expand config
    if arm_tag == "arm1":
        ssm_expand = args.expand
        ssm_expand_pattern = None
        config_label = f"expand{ssm_expand}"
    else:
        ssm_expand = 2  # default for standalone M blocks
        ssm_expand_pattern = ARM2_PATTERNS[args.pattern]
        config_label = f"het_{args.pattern}"

    print(f"Appendix A ({arm_tag}): T:M Ratio Width Transfer")
    print(f"  arch={ARCH}, width={args.width}, depth={DEPTH}")
    print(f"  scheme={args.scheme}, lr={args.lr}")
    print(f"  config={config_label}")
    if ssm_expand_pattern:
        print(f"  expand_pattern={ssm_expand_pattern}")
    else:
        print(f"  ssm_expand={ssm_expand}")
    print(f"  device={device}, seed={args.seed}, steps={args.max_steps}")

    model, config, n_params = build_model(
        args.width, args.scheme, ssm_expand, ssm_expand_pattern,
        vocab_size, device,
    )
    model.train()
    print(f"  Parameters: {n_params:,}  Layers: {config.n_layers}")
    print(f"  d_model={config.d_model}  n_heads={config.n_heads}  d_ffn={config.d_ffn}")

    # Optimizer + scheduler
    param_groups = build_param_groups(model, args.scheme, args.lr, config)
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=args.warmup_steps,
        max_steps=args.max_steps, min_lr=1e-6,
    )

    # Data
    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.bin"
    if not train_path.exists():
        print(f"ERROR: Training data not found at {train_path}")
        sys.exit(1)

    dataset = TokenDataset(train_path, seq_len=args.seq_len, dtype="uint16")
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=TokenCollator(), num_workers=2,
        pin_memory=torch.cuda.is_available(), drop_last=True,
    )

    # Training loop
    losses = []
    data_iter = iter(loader)
    random_baseline = math.log(vocab_size)

    for step in range(args.max_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)

        result = model(input_ids, targets=targets)
        loss = result["loss"]

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        losses.append(loss_val)

        if math.isnan(loss_val) or math.isinf(loss_val) or loss_val > 100:
            print(f"  Diverged at step {step}: loss={loss_val}")
            break

        if step % 100 == 0:
            print(f"  step {step:4d}  loss={loss_val:.4f}")

    # Analysis
    final_loss = losses[-1] if losses else float("nan")
    diverged = math.isnan(final_loss) or math.isinf(final_loss) or final_loss > 100
    relative_improvement = (random_baseline - final_loss) / random_baseline if not diverged else 0.0
    spike_count, spike_steps = detect_spikes(losses)

    print(f"\n  Final loss:    {final_loss:.4f}")
    print(f"  Baseline:      {random_baseline:.4f}")
    print(f"  Rel. improve:  {relative_improvement:.4f}")
    print(f"  Diverged:      {diverged}")
    print(f"  Spikes:        {spike_count}")

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fname = f"{ARCH}_{config_label}_w{args.width}_{args.scheme}_lr{args.lr}.json"
    out_path = output_dir / fname

    results = {
        "config": {
            "phase": f"appendix_a_{arm_tag}",
            "arch": ARCH,
            "depth": DEPTH,
            "width": args.width,
            "scheme": args.scheme,
            "lr": args.lr,
            "seed": args.seed,
            "ssm_expand": ssm_expand,
            "ssm_expand_pattern": ssm_expand_pattern,
            "config_label": config_label,
            "vocab_size": vocab_size,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "warmup_steps": args.warmup_steps,
            "n_params": n_params,
            "n_layers": config.n_layers,
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "d_ffn": config.d_ffn,
            "layer_pattern": config.layer_pattern,
        },
        "losses": losses,
        "final_loss": final_loss,
        "random_baseline": random_baseline,
        "relative_improvement": relative_improvement,
        "diverged": diverged,
        "spike_count": spike_count,
        "spike_steps": spike_steps[:20],
        "actual_steps": len(losses),
    }

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  Results saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Appendix A: T:M ratio width transfer in hybrid blocks",
    )
    sub = parser.add_subparsers(dest="arm", required=True)

    # --- Arm 1: Uniform T:M ratio ---
    p1 = sub.add_parser("arm1", help="Uniform ssm_expand across all layers")
    p1.add_argument("--expand", type=int, required=True, choices=ARM1_EXPANDS)
    p1.add_argument("--width", type=int, required=True, choices=WIDTHS)
    p1.add_argument("--scheme", type=str, required=True, choices=SCHEMES)
    p1.add_argument("--lr", type=float, required=True)
    p1.add_argument("--seed", type=int, default=42)
    p1.add_argument("--data-dir", type=str, default="data/wikitext2")
    p1.add_argument("--output-dir", type=str, default="results/appendix_a")
    p1.add_argument("--max-steps", type=int, default=2000)
    p1.add_argument("--warmup-steps", type=int, default=100)
    p1.add_argument("--batch-size", type=int, default=64)
    p1.add_argument("--seq-len", type=int, default=128)

    # --- Arm 2: Heterogeneous T:M ratio ---
    p2 = sub.add_parser("arm2", help="Per-layer ssm_expand (heterogeneous H blocks)")
    p2.add_argument("--pattern", type=str, required=True,
                    choices=list(ARM2_PATTERNS.keys()))
    p2.add_argument("--width", type=int, required=True, choices=WIDTHS)
    p2.add_argument("--scheme", type=str, required=True, choices=SCHEMES)
    p2.add_argument("--lr", type=float, required=True)
    p2.add_argument("--seed", type=int, default=42)
    p2.add_argument("--data-dir", type=str, default="data/wikitext2")
    p2.add_argument("--output-dir", type=str, default="results/appendix_a")
    p2.add_argument("--max-steps", type=int, default=2000)
    p2.add_argument("--warmup-steps", type=int, default=100)
    p2.add_argument("--batch-size", type=int, default=64)
    p2.add_argument("--seq-len", type=int, default=128)

    args = parser.parse_args()
    run_train(args, args.arm)


if __name__ == "__main__":
    main()
