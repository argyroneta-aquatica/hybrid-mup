"""Phase 2: Depth accumulation experiments.

Subcommands:
  2a-fwd   — Forward analysis for serial architectures (MTMT, TMTM, TT, MM)
  2a-train — Training stability for serial architectures
  2b-fwd   — Forward analysis for hybrid architectures (HTHT, THTH, HHHH, MHMH)
  2b-train — Training stability for hybrid architectures

Usage:
    python scripts/phase2/run.py 2a-fwd --arch MTMT --depth 8 --scheme mup_blockwise
    python scripts/phase2/run.py 2a-train --arch MTMT --depth 8 --scheme mup_blockwise --lr 0.01 --data-dir data/wikitext2
    python scripts/phase2/run.py 2b-fwd --arch HTHT --depth 8 --scheme mup_blockwise
    python scripts/phase2/run.py 2b-train --arch HTHT --depth 8 --scheme mup_blockwise --lr 0.01 --data-dir data/wikitext2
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
from scipy.stats import kurtosis, skew

from model.hybrid_lm import HybridLM
from model.blocks.mamba_block import MambaBlock
from model.blocks.transformer_block import TransformerBlock
from parameterization.config_builder import (
    build_phase2a_model_config,
    build_phase2b_model_config,
    PHASE2A_ARCHS,
    PHASE2A_DEPTHS,
    PHASE2B_ARCHS,
    PHASE2B_DEPTHS,
)
from parameterization.hooks import ActivationRecorder
from parameterization.schemes import apply_parameterization, build_param_groups, VALID_SCHEMES
from utils.seed import set_seed


# 5 scheme variants: sp, mup_naive, mup_blockwise (legacy), mup_blockwise_depth,
# and mup_blockwise_faithful (Vankadara Table 1 prescription anchored at n_u_ref).
SCHEME_VARIANTS = ("sp", "mup_naive", "mup_blockwise", "mup_blockwise_depth", "mup_blockwise_faithful")
LRS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def coordinate_stats(tensor: torch.Tensor, coord_idx: int = 0) -> dict:
    """Compute coordinate statistics across batch and sequence at a single coordinate."""
    vals = tensor[:, :, coord_idx].flatten().float()
    return {
        "mean": vals.mean().item(),
        "std": vals.std().item(),
        "abs_mean": vals.abs().mean().item(),
        "kurtosis": float(kurtosis(vals.cpu().numpy(), fisher=True)),
        "skewness": float(skew(vals.cpu().numpy())),
    }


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


def parse_scheme_variant(variant: str) -> tuple[str, bool]:
    """Parse a scheme variant into (scheme_name, depth_scaling).

    'mup_blockwise_depth' -> ('mup_blockwise', True)
    'mup_blockwise'       -> ('mup_blockwise', False)
    'sp'                  -> ('sp', False)
    """
    if variant == "mup_blockwise_depth":
        return "mup_blockwise", True
    return variant, False


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


def build_model(
    arch: str,
    depth: int,
    scheme: str,
    width: int,
    vocab_size: int,
    depth_scaling: bool,
    device: torch.device,
    hybrid_mode: str = "parallel",
    hybrid_merge: str = "add",
):
    """Build and parameterize a model for Phase 2 experiments.

    Dispatches to build_phase2a_model_config for serial architectures (MTMT, TMTM, TT, MM)
    or build_phase2b_model_config for hybrid architectures (HTHT, THTH, HHHH, MHMH).
    """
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
        raise ValueError(f"Unknown arch '{arch}', must be one of {PHASE2A_ARCHS + PHASE2B_ARCHS}")
    model = HybridLM(config).to(device)
    apply_parameterization(model, scheme, config)
    n_params = sum(p.numel() for p in model.parameters())
    return model, config, n_params


# ---------------------------------------------------------------------------
# Phase 2a-fwd: Forward analysis
# ---------------------------------------------------------------------------


def run_fwd(args: argparse.Namespace, phase_tag: str) -> None:
    """Forward analysis — shared by 2a-fwd and 2b-fwd."""
    set_seed(args.seed)

    scheme, depth_scaling = parse_scheme_variant(args.scheme)
    if args.depth_scaling:
        depth_scaling = True

    hybrid_mode = getattr(args, "hybrid_mode", "parallel")
    hybrid_merge = getattr(args, "hybrid_merge", "add")

    vocab_size = 1024
    seq_len = 128
    batch_size = 64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Phase {phase_tag}: arch={args.arch}, depth={args.depth}, scheme={args.scheme}")
    print(f"  width={args.width}, depth_scaling={depth_scaling}")
    if args.arch in PHASE2B_ARCHS:
        print(f"  hybrid_mode={hybrid_mode}, hybrid_merge={hybrid_merge}")
    print(f"  device={device}, seed={args.seed}")

    model, config, n_params = build_model(
        args.arch, args.depth, scheme, args.width, vocab_size, depth_scaling, device,
        hybrid_mode=hybrid_mode, hybrid_merge=hybrid_merge,
    )
    model.eval()
    print(f"  Parameters: {n_params:,}  Layers: {config.n_layers}")

    # --- Activation hooks ---
    recorder = ActivationRecorder(model)
    recorder.install()

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    with torch.no_grad():
        model(input_ids)

    activations = recorder.get_activations()

    # Layer-wise coordinate check: stats at every block output + residual branch
    layer_coords = []
    residual_coords = []
    for i in range(config.n_layers):
        out_key = f"block_{i}_output"
        res_key = f"block_{i}_pre_residual"
        if out_key in activations:
            stats = coordinate_stats(activations[out_key])
            stats["layer"] = i
            layer_coords.append(stats)
        if res_key in activations:
            stats = coordinate_stats(activations[res_key])
            stats["layer"] = i
            residual_coords.append(stats)

    # Final layer stats
    final_key = f"block_{config.n_layers - 1}_output"
    final_layer = {}
    if final_key in activations:
        act = activations[final_key]
        final_layer = coordinate_stats(act)

    # Boundary stats: M->T and T->M transitions
    boundary_stats = []
    pattern = config.layer_pattern
    for i in range(1, len(pattern)):
        prev_type = pattern[i - 1]
        curr_type = pattern[i]
        if prev_type != curr_type:
            # This is a block-type boundary; check the input to block i
            key = f"block_{i}_output"
            in_key = f"block_{i - 1}_output"
            if in_key in activations:
                act = activations[in_key]
                coords = act[0, 0, :].float().cpu().numpy()
                boundary_stats.append({
                    "layer": i,
                    "type": f"{prev_type}->{curr_type}",
                    "kurtosis": float(kurtosis(coords, fisher=True)),
                })

    recorder.remove()

    # --- Gradient statistics (per-block norm) ---
    model.train()
    model.zero_grad()
    result = model(input_ids, targets=targets)
    loss = result["loss"]
    loss.backward()

    gradient_norms = []
    for i, block in enumerate(model.blocks):
        total_sq = 0.0
        total_abs = 0.0
        n_elems = 0
        for p in block.parameters():
            if p.grad is not None:
                grad = p.grad.float()
                total_sq += grad.norm().item() ** 2
                total_abs += grad.abs().sum().item()
                n_elems += grad.numel()
        gradient_norms.append({
            "layer": i,
            "norm": total_sq ** 0.5,
            "abs_mean": total_abs / max(n_elems, 1),
        })

    # --- Save ---
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = {
            "phase": phase_tag,
            "arch": args.arch,
            "depth": args.depth,
            "width": args.width,
            "scheme": args.scheme,
            "depth_scaling": depth_scaling,
            "seed": args.seed,
            "vocab_size": vocab_size,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "n_params": n_params,
            "n_layers": config.n_layers,
            "d_model": config.d_model,
            "layer_pattern": config.layer_pattern,
    }
    if args.arch in PHASE2B_ARCHS:
        cfg_dict["hybrid_mode"] = hybrid_mode
        cfg_dict["hybrid_merge"] = hybrid_merge

    results = {
        "config": cfg_dict,
        "layer_coords": layer_coords,
        "residual_coords": residual_coords,
        "final_layer": final_layer,
        "gradient_norms": gradient_norms,
        "boundary_stats": boundary_stats,
        "loss_at_init": loss.item(),
    }

    ds_tag = "_depthscaled" if depth_scaling else ""
    fname = f"{args.arch}_d{args.depth}_w{args.width}_{args.scheme}{ds_tag}.json"
    out_path = output_dir / fname
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Loss at init: {loss.item():.4f}")
    print(f"  Results saved to: {out_path}")
    print(f"\n  Layer coordinate check (abs_mean):")
    for lc in layer_coords:
        print(f"    layer {lc['layer']:3d}  abs_mean={lc['abs_mean']:.6f}  std={lc['std']:.6f}")


# ---------------------------------------------------------------------------
# Phase 2a-train: Training stability
# ---------------------------------------------------------------------------


def run_train(args: argparse.Namespace, phase_tag: str) -> None:
    """Training stability — shared by 2a-train and 2b-train."""
    from torch.utils.data import DataLoader
    from data.collator import TokenCollator
    from data.dataset import TokenDataset
    from training.scheduler import CosineWarmupScheduler

    scheme, depth_scaling = parse_scheme_variant(args.scheme)
    if args.depth_scaling:
        depth_scaling = True

    hybrid_mode = getattr(args, "hybrid_mode", "parallel")
    hybrid_merge = getattr(args, "hybrid_merge", "add")

    set_seed(args.seed)

    vocab_size = 50257
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Phase {phase_tag}: arch={args.arch}, depth={args.depth}, scheme={args.scheme}, lr={args.lr}")
    print(f"  width={args.width}, depth_scaling={depth_scaling}")
    if args.arch in PHASE2B_ARCHS:
        print(f"  hybrid_mode={hybrid_mode}, hybrid_merge={hybrid_merge}")
    print(f"  device={device}, seed={args.seed}, steps={args.max_steps}")

    model, config, n_params = build_model(
        args.arch, args.depth, scheme, args.width, vocab_size, depth_scaling, device,
        hybrid_mode=hybrid_mode, hybrid_merge=hybrid_merge,
    )
    model.train()
    print(f"  Parameters: {n_params:,}  Layers: {config.n_layers}")

    # Optimizer + scheduler
    param_groups = build_param_groups(model, scheme, args.lr, config)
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

    cfg_dict = {
            "phase": phase_tag,
            "arch": args.arch,
            "depth": args.depth,
            "width": args.width,
            "scheme": args.scheme,
            "depth_scaling": depth_scaling,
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
            "split_projections": config.ssm_split_projections,
    }
    if args.arch in PHASE2B_ARCHS:
        cfg_dict["hybrid_mode"] = hybrid_mode
        cfg_dict["hybrid_merge"] = hybrid_merge

    results = {
        "config": cfg_dict,
        "losses": losses,
        "final_loss": final_loss,
        "random_baseline": random_baseline,
        "relative_improvement": relative_improvement,
        "diverged": diverged,
        "spike_count": spike_count,
        "spike_steps": spike_steps[:20],
        "actual_steps": len(losses),
    }

    ds_tag = "_depthscaled" if depth_scaling else ""
    fname = f"{args.arch}_d{args.depth}_w{args.width}_{args.scheme}{ds_tag}_lr{args.lr}.json"
    out_path = output_dir / fname
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  Results saved to: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2: Depth accumulation experiments (serial + hybrid architectures)",
    )
    sub = parser.add_subparsers(dest="phase", required=True)

    # Shared args helpers
    def add_common_args(p, arch_choices):
        p.add_argument("--arch", type=str, required=True, choices=arch_choices)
        p.add_argument("--depth", type=int, required=True, choices=PHASE2A_DEPTHS)
        p.add_argument("--scheme", type=str, required=True, choices=SCHEME_VARIANTS)
        p.add_argument("--width", type=int, default=512)
        p.add_argument("--depth-scaling", action="store_true",
                        help="Force depth scaling on (overrides scheme variant)")
        p.add_argument("--seed", type=int, default=42)

    def add_hybrid_args(p):
        p.add_argument("--hybrid-mode", type=str, default="parallel",
                        choices=("parallel", "sequential"))
        p.add_argument("--hybrid-merge", type=str, default="add",
                        choices=("add", "gate", "concat"))

    def add_train_args(p, default_output_dir):
        p.add_argument("--lr", type=float, required=True)
        p.add_argument("--data-dir", type=str, default="data/wikitext2")
        p.add_argument("--output-dir", type=str, default=default_output_dir)
        p.add_argument("--max-steps", type=int, default=2000)
        p.add_argument("--warmup-steps", type=int, default=100)
        p.add_argument("--batch-size", type=int, default=64)
        p.add_argument("--seq-len", type=int, default=128)

    # --- Phase 2a-fwd ---
    p = sub.add_parser("2a-fwd", help="Forward analysis for serial architectures")
    add_common_args(p, PHASE2A_ARCHS)
    p.add_argument("--output-dir", type=str, default="results/phase2a_fwd")

    # --- Phase 2a-train ---
    p = sub.add_parser("2a-train", help="Training stability for serial architectures")
    add_common_args(p, PHASE2A_ARCHS)
    add_train_args(p, "results/phase2a_train")

    # --- Phase 2b-fwd ---
    p = sub.add_parser("2b-fwd", help="Forward analysis for hybrid architectures")
    add_common_args(p, PHASE2B_ARCHS)
    add_hybrid_args(p)
    p.add_argument("--output-dir", type=str, default="results/phase2b_fwd")

    # --- Phase 2b-train ---
    p = sub.add_parser("2b-train", help="Training stability for hybrid architectures")
    add_common_args(p, PHASE2B_ARCHS)
    add_hybrid_args(p)
    add_train_args(p, "results/phase2b_train")

    args = parser.parse_args()

    if args.phase == "2a-fwd":
        run_fwd(args, "2a-fwd")
    elif args.phase == "2a-train":
        run_train(args, "2a-train")
    elif args.phase == "2b-fwd":
        run_fwd(args, "2b-fwd")
    elif args.phase == "2b-train":
        run_train(args, "2b-train")


if __name__ == "__main__":
    main()
