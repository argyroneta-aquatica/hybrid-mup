"""Exp 023: Mamba-2 compatibility test.

Tests whether naive μP LR transfer holds when replacing Mamba-1 (S6) blocks
with Mamba-2 (SSD) blocks. Uses mamba_ssm.Mamba2 as a drop-in replacement.

Architecture: MHMH with M blocks swapped from MambaBlock to Mamba2Block.

Usage:
    # Inside container (mamba-ssm required)
    python scripts/exp023/run.py \
        --arch MHMH --width 256 --scheme mup_naive --lr 1.0 \
        --max-steps 2000 --data-dir data/wikitext103 \
        --output-dir results/exp023_mamba2_v2_fixedsched
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.hybrid_lm import HybridLM
from model.blocks.mamba_block import MambaBlock
from model.blocks.mamba2_block import Mamba2Block
from data.collator import TokenCollator
from data.dataset import TokenDataset
from parameterization.config_builder import (
    build_phase2b_model_config,
)
from parameterization.schemes import apply_parameterization, build_param_groups
from training.scheduler import CosineWarmupScheduler
from utils.seed import set_seed

DEPTH = 16


def detect_data_format(data_dir: Path) -> tuple[str, int]:
    for meta_name in ("meta.json", "train.meta.json"):
        meta_path = data_dir / meta_name
        if meta_path.exists():
            import json as _json
            meta = _json.load(open(meta_path))
            return meta.get("dtype", "uint16"), meta.get("vocab_size", 50257)
    train_path = data_dir / "train.bin"
    sample = np.fromfile(str(train_path), dtype=np.uint32, count=100000)
    max_id = int(sample.max())
    if max_id >= 65536:
        full_data = np.fromfile(str(train_path), dtype=np.uint32)
        max_id = int(full_data.max())
        return "uint32", 100277 if max_id < 100277 else max_id + 1
    return "uint16", 50257


def build_model(arch, width, scheme, vocab_size, device):
    """Build MHMH model, then swap MambaBlock → Mamba2Block."""
    config = build_phase2b_model_config(
        arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
        depth_scaling=False, hybrid_mode="parallel",
        hybrid_merge="add", ssm_split_projections=False,
    )
    model = HybridLM(config).to(device)

    # Swap M blocks from Mamba-1 to Mamba-2
    n_swapped = 0
    for i, block in enumerate(model.blocks):
        if isinstance(block, MambaBlock):
            mamba2 = Mamba2Block(config, layer_idx=i).to(device)
            model.blocks[i] = mamba2
            n_swapped += 1
    print(f"  Swapped {n_swapped} MambaBlock → Mamba2Block")

    # Apply parameterization after swap (re-inits all weights)
    apply_parameterization(model, scheme, config)
    n_params = sum(p.numel() for p in model.parameters())
    return model, config, n_params


@torch.no_grad()
def evaluate(model, eval_loader, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in eval_loader:
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        result = model(input_ids, targets=targets)
        total_loss += result["loss"].item()
        n_batches += 1
    model.train()
    return total_loss / n_batches if n_batches > 0 else float("nan")


def run_train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    if not train_path.exists():
        print(f"ERROR: Training data not found at {train_path}")
        sys.exit(1)

    dtype, vocab_size = detect_data_format(data_dir)

    print(f"Exp 023: Mamba-2 Compatibility Test")
    print(f"  arch={args.arch}, width={args.width}, depth={DEPTH}")
    print(f"  scheme={args.scheme}, lr={args.lr}")
    print(f"  device={device}, seed={args.seed}")
    print(f"  steps={args.max_steps}, eval_interval={args.eval_interval}")

    model, config, n_params = build_model(
        args.arch, args.width, args.scheme, vocab_size, device,
    )
    model.train()
    print(f"  Parameters: {n_params:,}")

    param_groups = build_param_groups(model, args.scheme, args.lr, config)
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=args.warmup_steps,
        max_steps=args.max_steps, min_lr=1e-6,
    )

    train_dataset = TokenDataset(train_path, seq_len=args.seq_len, dtype=dtype)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=TokenCollator(), num_workers=2,
        pin_memory=torch.cuda.is_available(), drop_last=True,
    )

    eval_loader = None
    if val_path.exists():
        val_dataset = TokenDataset(val_path, seq_len=args.seq_len, dtype=dtype)
        eval_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=TokenCollator(), num_workers=2,
            pin_memory=torch.cuda.is_available(), drop_last=True,
        )

    losses = []
    eval_checkpoints = {}
    data_iter = iter(train_loader)
    random_baseline = math.log(vocab_size)

    grad_accum = args.grad_accum

    for step in range(args.max_steps):
        optimizer.zero_grad()
        accum_loss = 0.0

        for _micro in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            input_ids = batch["input_ids"].to(device)
            targets = batch["targets"].to(device)

            result = model(input_ids, targets=targets)
            loss = result["loss"] / grad_accum
            loss.backward()
            accum_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        loss_val = accum_loss
        losses.append(loss_val)

        if math.isnan(loss_val) or math.isinf(loss_val) or loss_val > 100:
            print(f"  Diverged at step {step}: loss={loss_val}")
            break

        if step % 100 == 0:
            print(f"  step {step:5d}  loss={loss_val:.4f}")

        if (step + 1) % args.eval_interval == 0 or step + 1 == args.max_steps:
            if eval_loader is not None:
                eval_loss = evaluate(model, eval_loader, device)
                eval_checkpoints[step + 1] = eval_loss
                print(f"  step {step + 1:5d}  eval_loss={eval_loss:.4f}")

    final_loss = losses[-1] if losses else float("nan")
    diverged = math.isnan(final_loss) or math.isinf(final_loss) or final_loss > 100
    relative_improvement = (random_baseline - final_loss) / random_baseline if not diverged else 0.0

    final_eval_loss = None
    if eval_loader is not None and not diverged:
        final_eval_loss = evaluate(model, eval_loader, device)
        print(f"\n  Final eval loss: {final_eval_loss:.4f}")

    print(f"\n  Final train loss: {final_loss:.4f}")
    print(f"  Diverged:         {diverged}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fname = f"MHMH_d{DEPTH}_w{args.width}_{args.scheme}_lr{args.lr}.json"
    out_path = output_dir / fname

    results = {
        "config": {
            "phase": "exp023_mamba2",
            "arch": args.arch,
            "mamba_version": 2,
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
            "eval_interval": args.eval_interval,
            "n_params": n_params,
            "n_layers": config.n_layers,
            "d_model": config.d_model,
            "layer_pattern": config.layer_pattern,
        },
        "losses": losses,
        "eval_checkpoints": {str(k): v for k, v in eval_checkpoints.items()},
        "final_loss": final_loss,
        "final_eval_loss": final_eval_loss,
        "random_baseline": random_baseline,
        "relative_improvement": relative_improvement,
        "diverged": diverged,
        "actual_steps": len(losses),
    }

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Exp 023: Mamba-2 compatibility test",
    )
    parser.add_argument("--arch", type=str, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--scheme", type=str, required=True, choices=("sp", "mup_naive"))
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data/wikitext103")
    parser.add_argument("--output-dir", type=str, default="results/exp023_mamba2_v2_fixedsched")
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="Gradient accumulation steps (effective batch = batch_size * grad_accum)")

    args = parser.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
