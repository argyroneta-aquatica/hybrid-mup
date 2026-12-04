"""Phase 2a supplementary: Higher LR sweep for uP schemes.

Phase 2a found that all uP schemes peak at lr=0.3 (the highest tested), suggesting
they may benefit from even higher LRs. This script extends the LR range to {0.3, 1.0, 3.0, 10.0, 30.0}
for uP schemes only (SP is excluded as it already diverges at lr=0.3).

Tests both serial (Phase 2a) and hybrid (Phase 2b) architectures.

Usage:
    python scripts/phase2/run_2a_highlr.py --arch MTMT --depth 8 --scheme mup_blockwise --lr 1.0 --data-dir data/wikitext2
    python scripts/phase2/run_2a_highlr.py --arch HHHH --depth 16 --scheme mup_naive --lr 3.0 --data-dir data/wikitext2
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


# Only uP schemes — SP already diverges at lr=0.3
UP_SCHEMES = ("mup_naive", "mup_blockwise", "mup_blockwise_faithful")
HIGH_LRS = (0.3, 1.0, 3.0, 10.0, 30.0)
ALL_ARCHS = PHASE2A_ARCHS + PHASE2B_ARCHS
DEPTHS = (4, 8, 16, 32)


def parse_scheme_variant(variant: str) -> tuple[str, bool]:
    if variant == "mup_blockwise_depth":
        return "mup_blockwise", True
    return variant, False


def build_model(arch, depth, scheme, width, vocab_size, depth_scaling, device,
                hybrid_mode="parallel", hybrid_merge="add"):
    use_split = scheme in ("mup_blockwise", "mup_blockwise_faithful")
    if arch in PHASE2A_ARCHS:
        config = build_phase2a_model_config(
            arch=arch, depth=depth, width=width, vocab_size=vocab_size,
            depth_scaling=depth_scaling, ssm_split_projections=use_split,
        )
    elif arch in PHASE2B_ARCHS:
        config = build_phase2b_model_config(
            arch=arch, depth=depth, width=width, vocab_size=vocab_size,
            depth_scaling=depth_scaling, hybrid_mode=hybrid_mode,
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


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2 supplementary: Higher LR sweep for uP schemes",
    )
    parser.add_argument("--arch", type=str, required=True, choices=ALL_ARCHS)
    parser.add_argument("--depth", type=int, required=True, choices=DEPTHS)
    parser.add_argument("--scheme", type=str, required=True, choices=UP_SCHEMES)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data/wikitext2")
    parser.add_argument("--output-dir", type=str, default="results/phase2_highlr")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--hybrid-mode", type=str, default="parallel",
                        choices=("parallel", "sequential"))
    parser.add_argument("--hybrid-merge", type=str, default="add",
                        choices=("add", "gate", "concat"))
    args = parser.parse_args()

    set_seed(args.seed)
    if not torch.cuda.is_available():
        # Refuse the silent CPU fallback. On CPU this runs glacially AND uses the
        # Blelloch scan instead of the mamba kernel (the wrong backend for the A6
        # comparison). A transient CUDA-unavailable at task startup should fail
        # fast so the caller's per-file skip-guard reruns the cell later, rather
        # than wedging a GPU slot for hours pretending to train on CPU.
        print("ERROR: CUDA unavailable — refusing CPU fallback; exiting (rc=3) for retry.",
              file=sys.stderr)
        sys.exit(3)
    device = torch.device("cuda")
    vocab_size = 50257

    print(f"Phase 2 high-LR sweep: arch={args.arch}, depth={args.depth}, "
          f"scheme={args.scheme}, lr={args.lr}")
    print(f"  device={device}, seed={args.seed}, steps={args.max_steps}")

    model, config, n_params = build_model(
        args.arch, args.depth, args.scheme, args.width, vocab_size,
        depth_scaling=False, device=device,
        hybrid_mode=args.hybrid_mode, hybrid_merge=args.hybrid_merge,
    )
    model.train()
    print(f"  Parameters: {n_params:,}  Layers: {config.n_layers}")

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

    fname = f"{args.arch}_d{args.depth}_w{args.width}_{args.scheme}_lr{args.lr}.json"
    out_path = output_dir / fname

    results = {
        "config": {
            "phase": "2-highlr",
            "arch": args.arch,
            "depth": args.depth,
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


if __name__ == "__main__":
    main()
