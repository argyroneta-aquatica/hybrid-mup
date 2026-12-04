"""Phase 1: Boundary signal propagation experiment.

Subcommands:
  1a  — Forward analysis at initialization (coordinate check, distribution, gradients)
  1b  — Training stability on WikiText-2 (1000-step loss curve, spike detection)
  1c  — A_log LR multiplier sweep for block-wise μP (Mamba-containing archs only)

Usage:
    python scripts/phase1/run.py 1a --arch MT --scheme sp --width 128
    python scripts/phase1/run.py 1b --arch MT --scheme sp --width 128 --lr 0.01 --data-dir data/wikitext2
    python scripts/phase1/run.py 1c --arch MT --width 128 --lr 0.01 --a-lr-mult 0.001 --data-dir data/wikitext2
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
from scipy.stats import shapiro, kurtosis, skew

from model.hybrid_lm import HybridLM
from parameterization.config_builder import build_phase1_model_config, VALID_ARCHS
from parameterization.hooks import ActivationRecorder
from parameterization.schemes import apply_parameterization, build_param_groups, VALID_SCHEMES
from utils.seed import set_seed


# ---------------------------------------------------------------------------
# Phase 1a helpers
# ---------------------------------------------------------------------------


def coordinate_check(activation: torch.Tensor, name: str, coord_idx: int = 0) -> dict:
    """Compute coordinate statistics at a single coordinate across batch and sequence."""
    coord_values = activation[:, :, coord_idx].flatten().float()
    return {
        "name": name,
        "mean": coord_values.mean().item(),
        "std": coord_values.std().item(),
        "abs_mean": coord_values.abs().mean().item(),
        "kurtosis": float(kurtosis(coord_values.cpu().numpy(), fisher=True)),
        "skewness": float(skew(coord_values.cpu().numpy())),
    }


def distribution_analysis(activation: torch.Tensor) -> dict:
    """Analyze distribution at a fixed (batch, position) across coordinates."""
    coords = activation[0, 0, :].float().cpu().numpy()
    n = len(coords)

    if 3 <= n <= 5000:
        stat, p_value = shapiro(coords)
    else:
        stat, p_value = float("nan"), float("nan")

    abs_coords = abs(coords)
    mean_abs = abs_coords.mean()
    max_abs = abs_coords.max()

    return {
        "shapiro_stat": float(stat),
        "shapiro_p": float(p_value),
        "kurtosis": float(kurtosis(coords, fisher=True)),
        "max_abs_over_mean_abs": float(max_abs / mean_abs) if mean_abs > 0 else float("nan"),
        "n_coords": n,
    }


def gradient_statistics(model: torch.nn.Module) -> list[dict]:
    """Collect gradient norm and abs_mean for each parameter."""
    stats = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad.float()
            stats.append({
                "name": name,
                "grad_norm": grad.norm().item(),
                "grad_abs_mean": grad.abs().mean().item(),
                "param_shape": list(param.shape),
            })
    return stats


# ---------------------------------------------------------------------------
# Phase 1b helpers
# ---------------------------------------------------------------------------


def detect_spikes(losses: list[float], threshold: float = 3.0) -> tuple[int, list[int]]:
    """Detect loss spikes: steps where loss increases by > threshold * running_std."""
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


# ---------------------------------------------------------------------------
# Shared: model construction
# ---------------------------------------------------------------------------


def build_model(arch: str, scheme: str, width: int, vocab_size: int, device: torch.device):
    """Build and parameterize a 2-block model."""
    use_split = scheme in ("mup_blockwise", "mup_blockwise_faithful")
    config = build_phase1_model_config(
        arch=arch,
        width=width,
        vocab_size=vocab_size,
        ssm_split_projections=use_split,
    )
    model = HybridLM(config).to(device)
    apply_parameterization(model, scheme, config)
    n_params = sum(p.numel() for p in model.parameters())
    return model, config, n_params


# ---------------------------------------------------------------------------
# Phase 1a: Forward analysis
# ---------------------------------------------------------------------------


def run_phase1a(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    vocab_size = 1024
    seq_len = 128
    batch_size = 64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Phase 1a: arch={args.arch}, scheme={args.scheme}, width={args.width}")
    print(f"  device={device}, seed={args.seed}")

    model, config, n_params = build_model(args.arch, args.scheme, args.width, vocab_size, device)
    model.eval()
    print(f"  Parameters: {n_params:,}")

    # Activation hooks
    recorder = ActivationRecorder(model)
    recorder.install()

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    with torch.no_grad():
        model(input_ids)

    # Coordinate check
    activations = recorder.get_activations()
    coord_stats = []
    for point_name, act in activations.items():
        if act.dim() == 3 and act.shape[-1] > 0:
            coord_stats.append(coordinate_check(act, point_name, coord_idx=0))

    # Distribution analysis at boundary
    dist_analysis = {}
    if "block_0_output" in activations:
        dist_analysis = distribution_analysis(activations["block_0_output"])

    recorder.remove()

    # Gradient statistics
    model.train()
    model.zero_grad()
    result = model(input_ids, targets=targets)
    loss = result["loss"]
    loss.backward()
    grad_stats = gradient_statistics(model)

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "config": {
            "arch": args.arch,
            "scheme": args.scheme,
            "width": args.width,
            "seed": args.seed,
            "vocab_size": vocab_size,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "n_params": n_params,
            "d_model": config.d_model,
            "d_ffn": config.effective_d_ffn,
            "n_heads": config.n_heads,
            "ssm_d_state": config.ssm_d_state,
            "ssm_expand": config.ssm_expand,
            "split_projections": config.ssm_split_projections,
        },
        "coordinate_check": coord_stats,
        "distribution_analysis": dist_analysis,
        "gradient_statistics": grad_stats,
        "loss_at_init": loss.item(),
    }

    out_path = output_dir / f"{args.arch}_{args.scheme}_w{args.width}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Loss at init: {loss.item():.4f}")
    print(f"  Results saved to: {out_path}")
    print("\n  Coordinate check summary:")
    for s in coord_stats:
        print(f"    {s['name']:30s}  abs_mean={s['abs_mean']:.6f}  std={s['std']:.6f}")


# ---------------------------------------------------------------------------
# Phase 1b: Training stability
# ---------------------------------------------------------------------------


def run_phase1b(args: argparse.Namespace) -> None:
    from torch.utils.data import DataLoader
    from data.collator import TokenCollator
    from data.dataset import TokenDataset
    from training.scheduler import CosineWarmupScheduler

    set_seed(args.seed)

    vocab_size = 50257
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Phase 1b: arch={args.arch}, scheme={args.scheme}, width={args.width}, lr={args.lr}")
    print(f"  device={device}, seed={args.seed}, steps={args.max_steps}")

    model, config, n_params = build_model(args.arch, args.scheme, args.width, vocab_size, device)
    model.train()
    print(f"  Parameters: {n_params:,}")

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
        print("Run: python scripts/prepare_wikitext2.py first")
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
    print(f"  Baseline:      {random_baseline:.4f} (log vocab_size)")
    print(f"  Rel. improve:  {relative_improvement:.4f}")
    print(f"  Diverged:      {diverged}")
    print(f"  Spikes:        {spike_count}")

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "config": {
            "arch": args.arch,
            "scheme": args.scheme,
            "width": args.width,
            "lr": args.lr,
            "seed": args.seed,
            "vocab_size": vocab_size,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "warmup_steps": args.warmup_steps,
            "n_params": n_params,
            "d_model": config.d_model,
            "split_projections": config.ssm_split_projections,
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

    out_path = output_dir / f"{args.arch}_{args.scheme}_w{args.width}_lr{args.lr}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  Results saved to: {out_path}")


# ---------------------------------------------------------------------------
# Phase 1c: A_log LR multiplier sweep
# ---------------------------------------------------------------------------

PHASE1C_ARCHS = ["MT", "TM", "MM"]  # Mamba-containing only (TT has no A_log)
A_LR_MULTS = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]


def run_phase1c(args: argparse.Namespace) -> None:
    from torch.utils.data import DataLoader
    from data.collator import TokenCollator
    from data.dataset import TokenDataset
    from training.scheduler import CosineWarmupScheduler

    if args.arch not in PHASE1C_ARCHS:
        print(f"ERROR: Phase 1c only supports Mamba-containing archs: {PHASE1C_ARCHS}")
        print(f"  Got: {args.arch} (TT has no A_log parameters)")
        sys.exit(1)

    set_seed(args.seed)

    vocab_size = 50257
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Phase 1c: arch={args.arch}, width={args.width}, lr={args.lr}, a_lr_mult={args.a_lr_mult}")
    print(f"  device={device}, seed={args.seed}, steps={args.max_steps}")

    model, config, n_params = build_model(args.arch, "mup_blockwise", args.width, vocab_size, device)
    model.train()
    print(f"  Parameters: {n_params:,}")

    # Optimizer with a_lr_mult override
    param_groups = build_param_groups(model, "mup_blockwise", args.lr, config, a_lr_mult=args.a_lr_mult)

    # Compute effective A_log LR for reporting
    d_inner = config.d_model * config.ssm_expand
    if args.a_lr_mult is not None:
        effective_a_lr = args.lr * args.a_lr_mult
    else:
        effective_a_lr = args.lr / d_inner

    print(f"  Effective A_log LR: {effective_a_lr:.6g}")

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
        print("Run: python scripts/prepare_wikitext2.py first")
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
    print(f"  Baseline:      {random_baseline:.4f} (log vocab_size)")
    print(f"  Rel. improve:  {relative_improvement:.4f}")
    print(f"  Diverged:      {diverged}")
    print(f"  Spikes:        {spike_count}")

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "config": {
            "arch": args.arch,
            "scheme": "mup_blockwise",
            "width": args.width,
            "lr": args.lr,
            "a_lr_mult": args.a_lr_mult,
            "effective_a_lr": effective_a_lr,
            "seed": args.seed,
            "vocab_size": vocab_size,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "warmup_steps": args.warmup_steps,
            "n_params": n_params,
            "d_model": config.d_model,
            "d_inner": d_inner,
            "split_projections": config.ssm_split_projections,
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

    out_path = output_dir / f"{args.arch}_w{args.width}_lr{args.lr}_alr{args.a_lr_mult}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  Results saved to: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: Boundary signal propagation experiments",
    )
    sub = parser.add_subparsers(dest="phase", required=True)

    # --- Phase 1a ---
    p1a = sub.add_parser("1a", help="Forward analysis at initialization")
    p1a.add_argument("--arch", type=str, required=True, choices=VALID_ARCHS)
    p1a.add_argument("--scheme", type=str, required=True, choices=VALID_SCHEMES)
    p1a.add_argument("--width", type=int, required=True)
    p1a.add_argument("--seed", type=int, default=42)
    p1a.add_argument("--output-dir", type=str, default="results/phase1a")

    # --- Phase 1b ---
    p1b = sub.add_parser("1b", help="Training stability on WikiText-2")
    p1b.add_argument("--arch", type=str, required=True, choices=VALID_ARCHS)
    p1b.add_argument("--scheme", type=str, required=True, choices=VALID_SCHEMES)
    p1b.add_argument("--width", type=int, required=True)
    p1b.add_argument("--lr", type=float, required=True)
    p1b.add_argument("--seed", type=int, default=42)
    p1b.add_argument("--data-dir", type=str, default="data/wikitext2")
    p1b.add_argument("--output-dir", type=str, default="results/phase1b")
    p1b.add_argument("--max-steps", type=int, default=1000)
    p1b.add_argument("--warmup-steps", type=int, default=50)
    p1b.add_argument("--batch-size", type=int, default=64)
    p1b.add_argument("--seq-len", type=int, default=128)

    # --- Phase 1c ---
    p1c = sub.add_parser("1c", help="A_log LR multiplier sweep (mup_blockwise only)")
    p1c.add_argument("--arch", type=str, required=True, choices=PHASE1C_ARCHS)
    p1c.add_argument("--width", type=int, required=True)
    p1c.add_argument("--lr", type=float, required=True)
    p1c.add_argument("--a-lr-mult", type=float, required=True)
    p1c.add_argument("--seed", type=int, default=42)
    p1c.add_argument("--data-dir", type=str, default="data/wikitext2")
    p1c.add_argument("--output-dir", type=str, default="results/phase1c")
    p1c.add_argument("--max-steps", type=int, default=1000)
    p1c.add_argument("--warmup-steps", type=int, default=50)
    p1c.add_argument("--batch-size", type=int, default=64)
    p1c.add_argument("--seq-len", type=int, default=128)

    args = parser.parse_args()

    if args.phase == "1a":
        run_phase1a(args)
    elif args.phase == "1b":
        run_phase1b(args)
    elif args.phase == "1c":
        run_phase1c(args)


if __name__ == "__main__":
    main()
