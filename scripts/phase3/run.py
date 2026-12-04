"""Phase 3: Width transfer validation for serial and hybrid architectures.

Tests whether the optimal learning rate found at a small proxy width (256)
transfers to larger widths (512, 1024) under different parameterization schemes.

Subcommands:
    3a  Serial architectures (MM, TT, MTMT)
    3b  Hybrid architectures (MHMH, HHHH, HTHT)

Usage:
    python scripts/phase3/run.py 3a --arch MTMT --width 512 --scheme mup_naive --lr 1.0 --data-dir data/wikitext2
    python scripts/phase3/run.py 3b --arch MHMH --width 1024 --scheme mup_blockwise --lr 0.3 --data-dir data/wikitext2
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
    build_phase2a_model_config,
    build_phase2b_model_config,
    PHASE2A_ARCHS,
    PHASE2B_ARCHS,
)
from parameterization.schemes import apply_parameterization, build_param_groups
from training.scheduler import CosineWarmupScheduler
from utils.seed import set_seed


PHASE3A_ARCHS = ("MM", "TT", "MTMT", "JAMBA")
PHASE3B_ARCHS = ("MHMH", "HHHH", "HTHT", "HMHM")
WIDTHS = (256, 512, 1024)
SCHEMES = ("sp", "mup_naive", "mup_blockwise", "mup_blockwise_faithful")
LRS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
DEPTH = 16


def parse_scheme_variant(variant: str) -> tuple[str, bool]:
    if variant == "mup_blockwise_depth":
        return "mup_blockwise", True
    return variant, False


def build_model(arch, width, scheme, vocab_size, device,
                hybrid_mode="parallel", hybrid_merge="add"):
    use_split = scheme in ("mup_blockwise", "mup_blockwise_faithful")
    if arch in PHASE2A_ARCHS:
        config = build_phase2a_model_config(
            arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
            depth_scaling=False, ssm_split_projections=use_split,
        )
    elif arch in PHASE2B_ARCHS:
        config = build_phase2b_model_config(
            arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
            depth_scaling=False, hybrid_mode=hybrid_mode,
            hybrid_merge=hybrid_merge, ssm_split_projections=use_split,
        )
    else:
        raise ValueError(f"Unknown arch '{arch}'")
    model = HybridLM(config).to(device)
    apply_parameterization(model, scheme, config)
    n_params = sum(p.numel() for p in model.parameters())
    return model, config, n_params


def detect_spikes(losses, threshold=3.0):
    if len(losses) < 10:
        return 0, []
    spike_steps = []
    window = 10
    for i in range(window, len(losses)):
        recent = losses[max(0, i - window):i]
        import numpy as np
        mean = np.mean(recent)
        std = np.std(recent)
        if std > 0 and (losses[i] - mean) > threshold * std:
            spike_steps.append(i)
    return len(spike_steps), spike_steps


def run_train(args, phase_tag):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = 50257

    print(f"Phase {phase_tag}: Width Transfer Validation")
    print(f"  arch={args.arch}, width={args.width}, depth={DEPTH}")
    print(f"  scheme={args.scheme}, lr={args.lr}")
    print(f"  device={device}, seed={args.seed}, steps={args.max_steps}")

    model, config, n_params = build_model(
        args.arch, args.width, args.scheme, vocab_size, device,
        hybrid_mode=getattr(args, "hybrid_mode", "parallel"),
        hybrid_merge=getattr(args, "hybrid_merge", "add"),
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

    micro_bs = getattr(args, "micro_batch_size", None) or args.batch_size
    if args.batch_size % micro_bs != 0:
        raise ValueError(
            f"batch_size ({args.batch_size}) must be divisible by micro_batch_size ({micro_bs})"
        )
    accum_steps = args.batch_size // micro_bs
    if accum_steps > 1:
        print(f"  micro_batch_size={micro_bs}, grad_accum_steps={accum_steps}")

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

        optimizer.zero_grad()
        accum_loss = 0.0
        for mi in range(accum_steps):
            s = mi * micro_bs
            e = s + micro_bs
            result = model(input_ids[s:e], targets=targets[s:e])
            micro_loss = result["loss"] / accum_steps
            micro_loss.backward()
            accum_loss += micro_loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        loss_val = accum_loss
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

    fname = f"{args.arch}_d{DEPTH}_w{args.width}_{args.scheme}_lr{args.lr}.json"
    out_path = output_dir / fname

    results = {
        "config": {
            "phase": phase_tag,
            "arch": args.arch,
            "depth": DEPTH,
            "width": args.width,
            "scheme": args.scheme,
            "lr": args.lr,
            "seed": args.seed,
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
        description="Phase 3: Width transfer validation",
    )
    sub = parser.add_subparsers(dest="phase", required=True)

    # --- Phase 3a ---
    p3a = sub.add_parser("3a", help="Serial architectures (MM, TT, MTMT)")
    p3a.add_argument("--arch", type=str, required=True, choices=PHASE3A_ARCHS)
    p3a.add_argument("--width", type=int, required=True, choices=WIDTHS)
    p3a.add_argument("--scheme", type=str, required=True, choices=SCHEMES)
    p3a.add_argument("--lr", type=float, required=True)
    p3a.add_argument("--seed", type=int, default=42)
    p3a.add_argument("--data-dir", type=str, default="data/wikitext2")
    p3a.add_argument("--output-dir", type=str, default="results/phase3a_v2_fixedsched")
    p3a.add_argument("--max-steps", type=int, default=2000)
    p3a.add_argument("--warmup-steps", type=int, default=100)
    p3a.add_argument("--batch-size", type=int, default=64)
    p3a.add_argument("--micro-batch-size", type=int, default=None,
                     help="If set, do gradient accumulation with batch_size // micro_batch_size steps")
    p3a.add_argument("--seq-len", type=int, default=128)

    # --- Phase 3b ---
    p3b = sub.add_parser("3b", help="Hybrid architectures (MHMH, HHHH, HTHT)")
    p3b.add_argument("--arch", type=str, required=True, choices=PHASE3B_ARCHS)
    p3b.add_argument("--width", type=int, required=True, choices=WIDTHS)
    p3b.add_argument("--scheme", type=str, required=True, choices=SCHEMES)
    p3b.add_argument("--lr", type=float, required=True)
    p3b.add_argument("--seed", type=int, default=42)
    p3b.add_argument("--data-dir", type=str, default="data/wikitext2")
    p3b.add_argument("--output-dir", type=str, default="results/phase3b_v2_fixedsched")
    p3b.add_argument("--max-steps", type=int, default=2000)
    p3b.add_argument("--warmup-steps", type=int, default=100)
    p3b.add_argument("--batch-size", type=int, default=64)
    p3b.add_argument("--micro-batch-size", type=int, default=None,
                     help="If set, do gradient accumulation with batch_size // micro_batch_size steps")
    p3b.add_argument("--seq-len", type=int, default=128)
    p3b.add_argument("--hybrid-mode", type=str, default="parallel",
                     choices=("parallel", "sequential"))
    p3b.add_argument("--hybrid-merge", type=str, default="add",
                     choices=("add", "gate", "concat"))

    args = parser.parse_args()

    if args.phase == "3a":
        run_train(args, "3a")
    elif args.phase == "3b":
        run_train(args, "3b")


if __name__ == "__main__":
    main()
