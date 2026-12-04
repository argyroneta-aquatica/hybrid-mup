"""FineWeb-Edu benchmark: width transfer on web-scale data.

Tests whether naive μP width transfer holds on diverse web data.
Training config (steps, warmup) to be finalized after Phase 3c results.

Usage:
    python scripts/fineweb/run.py --arch HHHH --width 256 --scheme mup_naive --lr 1.0 \\
        --max-steps 20000 --data-dir data/fineweb-edu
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

ARCHS = ("HHHH", "MHMH", "MTMT")
WIDTHS = (128, 256, 512, 1024, 2048)
SCHEMES = ("sp", "mup_naive")
DEPTH = 16


def detect_data_format(data_dir: Path) -> tuple[str, int]:
    """Detect dtype and vocab_size from the training data."""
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
        vocab_size = 100277 if max_id < 100277 else max_id + 1
        return "uint32", vocab_size
    else:
        return "uint16", 50257


def build_model(arch, width, scheme, vocab_size, device):
    use_split = scheme == "mup_blockwise"
    if arch in PHASE2A_ARCHS:
        config = build_phase2a_model_config(
            arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
            depth_scaling=False, ssm_split_projections=use_split,
        )
    elif arch in PHASE2B_ARCHS:
        config = build_phase2b_model_config(
            arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
            depth_scaling=False, hybrid_mode="parallel",
            hybrid_merge="add", ssm_split_projections=use_split,
        )
    else:
        raise ValueError(f"Unknown arch '{arch}'")
    model = HybridLM(config).to(device)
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


def detect_spikes(losses, threshold=3.0):
    if len(losses) < 10:
        return 0, []
    spike_steps = []
    window = 10
    for i in range(window, len(losses)):
        recent = losses[max(0, i - window):i]
        mean = np.mean(recent)
        std = np.std(recent)
        if std > 0 and (losses[i] - mean) > threshold * std:
            spike_steps.append(i)
    return len(spike_steps), spike_steps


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

    print(f"FineWeb-Edu Benchmark: Width Transfer")
    print(f"  arch={args.arch}, width={args.width}, depth={DEPTH}")
    print(f"  scheme={args.scheme}, lr={args.lr}")
    print(f"  device={device}, seed={args.seed}")
    print(f"  steps={args.max_steps}, eval_interval={args.eval_interval}")
    print(f"  data={args.data_dir}, dtype={dtype}, vocab_size={vocab_size}")

    model, config, n_params = build_model(
        args.arch, args.width, args.scheme, vocab_size, device,
    )
    model.train()
    print(f"  Parameters: {n_params:,}  Layers: {config.n_layers}")
    print(f"  d_model={config.d_model}  n_heads={config.n_heads}  d_ffn={config.d_ffn}")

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

    grad_accum = args.grad_accum
    effective_batch = args.batch_size * grad_accum
    if grad_accum > 1:
        print(f"  grad_accum={grad_accum}, effective_batch={effective_batch}")

    losses = []
    eval_checkpoints = {}
    data_iter = iter(train_loader)
    random_baseline = math.log(vocab_size)

    for step in range(args.max_steps):
        optimizer.zero_grad()
        step_loss = 0.0

        for micro in range(grad_accum):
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
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        loss_val = step_loss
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
            else:
                window = min(200, len(losses))
                train_mean = sum(losses[-window:]) / window
                eval_checkpoints[step + 1] = train_mean

    final_loss = losses[-1] if losses else float("nan")
    diverged = math.isnan(final_loss) or math.isinf(final_loss) or final_loss > 100
    relative_improvement = (random_baseline - final_loss) / random_baseline if not diverged else 0.0
    spike_count, spike_steps = detect_spikes(losses)

    final_eval_loss = None
    if eval_loader is not None and not diverged:
        final_eval_loss = evaluate(model, eval_loader, device)
        print(f"\n  Final eval loss: {final_eval_loss:.4f}")

    print(f"\n  Final train loss: {final_loss:.4f}")
    print(f"  Diverged:         {diverged}")
    print(f"  Eval checkpoints: {len(eval_checkpoints)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fname = f"{args.arch}_d{DEPTH}_w{args.width}_{args.scheme}_lr{args.lr}.json"
    out_path = output_dir / fname

    results = {
        "config": {
            "phase": "fineweb",
            "arch": args.arch,
            "depth": DEPTH,
            "width": args.width,
            "scheme": args.scheme,
            "lr": args.lr,
            "seed": args.seed,
            "vocab_size": vocab_size,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch": args.batch_size * args.grad_accum,
            "max_steps": args.max_steps,
            "warmup_steps": args.warmup_steps,
            "eval_interval": args.eval_interval,
            "n_params": n_params,
            "n_layers": config.n_layers,
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "d_ffn": config.d_ffn,
            "layer_pattern": config.layer_pattern,
            "data_dir": str(args.data_dir),
        },
        "losses": losses,
        "eval_checkpoints": {str(k): v for k, v in eval_checkpoints.items()},
        "final_loss": final_loss,
        "final_eval_loss": final_eval_loss,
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
        description="FineWeb-Edu benchmark: width transfer on web-scale data",
    )
    parser.add_argument("--arch", type=str, required=True, choices=ARCHS)
    parser.add_argument("--width", type=int, required=True, choices=WIDTHS)
    parser.add_argument("--scheme", type=str, required=True, choices=SCHEMES)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data/fineweb-edu")
    parser.add_argument("--output-dir", type=str, default="results/fineweb")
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
