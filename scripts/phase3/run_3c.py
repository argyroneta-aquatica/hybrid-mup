"""Phase 3c: Convergence validation of width transfer.

Tests whether naive μP width transfer (LR=1.0, 0.0% gap) holds at
convergence (20k steps) on WikiText-103. Includes 2k-step baseline to
bridge the dataset gap from Phase 3 (WikiText-2).

Three mixed architectures spanning the T+SSM design space:
  - HHHH: parallel T+M in every layer (full LR sweep)
  - MHMH: interleaved M + hybrid H blocks (narrow LR sweep)
  - MTMT: serial interleaving of standalone M and T blocks (narrow LR sweep)

Usage:
    # HHHH full sweep, 20k steps
    python scripts/phase3/run_3c.py --arch HHHH --width 512 --scheme mup_naive --lr 1.0 \\
        --max-steps 20000 --data-dir data/wikitext103

    # MTMT narrow sweep, 2k baseline
    python scripts/phase3/run_3c.py --arch MTMT --width 256 --scheme sp --lr 0.3 \\
        --max-steps 2000 --data-dir data/wikitext103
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
    build_gla_hybrid_config,
    PHASE2A_ARCHS,
    PHASE2B_ARCHS,
)
from parameterization.schemes import apply_parameterization, build_param_groups
from training.scheduler import CosineWarmupScheduler
from utils.seed import set_seed

# Accept every arch build_model() can dispatch (phase2a serial + phase2b hybrid).
# Keeping this as the union avoids the choices-list drifting narrower than the
# dispatch logic — e.g. MM/TT/HTHT/HMHM are valid but were previously rejected.
GLA_ARCHS = ("GTGT",)  # Gated Linear Attention hybrid (needs fla)
ARCHS = tuple(dict.fromkeys(PHASE2A_ARCHS + PHASE2B_ARCHS + GLA_ARCHS))
WIDTHS = (256, 512, 1024, 2048, 4096)
SCHEMES = ("sp", "mup_naive", "mup_blockwise", "mup_blockwise_faithful")
DEPTH = 16


def build_model(arch, width, scheme, vocab_size, device, depth=DEPTH):
    use_split = scheme in ("mup_blockwise", "mup_blockwise_faithful")
    if arch in PHASE2A_ARCHS:
        config = build_phase2a_model_config(
            arch=arch, depth=depth, width=width, vocab_size=vocab_size,
            depth_scaling=False, ssm_split_projections=use_split,
        )
    elif arch in PHASE2B_ARCHS:
        config = build_phase2b_model_config(
            arch=arch, depth=depth, width=width, vocab_size=vocab_size,
            depth_scaling=False, hybrid_mode="parallel",
            hybrid_merge="add", ssm_split_projections=use_split,
        )
    elif arch in GLA_ARCHS:  # GLA hybrid (no SSM split; naive μP / SP only)
        config = build_gla_hybrid_config(
            depth=depth, width=width, vocab_size=vocab_size, depth_scaling=False,
        )
    else:
        raise ValueError(f"Unknown arch '{arch}'")
    model = HybridLM(config).to(device)
    apply_parameterization(model, scheme, config)
    n_params = sum(p.numel() for p in model.parameters())
    return model, config, n_params


@torch.no_grad()
def evaluate(model, eval_loader, device):
    """Compute mean loss on evaluation set."""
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


def detect_data_format(data_dir: Path) -> tuple[str, int]:
    """Detect dtype and vocab_size from the training data.

    Tries meta files first, then probes the binary data directly.
    Returns (dtype_str, vocab_size).
    """
    import numpy as np

    # Try meta files
    for meta_name in ("meta.json", "train.meta.json"):
        meta_path = data_dir / meta_name
        if meta_path.exists():
            import json as _json
            meta = _json.load(open(meta_path))
            dtype = meta.get("dtype", "uint16")
            vocab = meta.get("vocab_size", 50257)
            return dtype, vocab

    # No meta file — probe the data to detect dtype and max token ID
    train_path = data_dir / "train.bin"
    file_size = train_path.stat().st_size
    # Heuristic: if file_size is divisible by 4 but token count would be
    # suspiciously small for uint32, try uint16 first
    n_tokens_u16 = file_size // 2
    n_tokens_u32 = file_size // 4

    # Try uint32 first — check if max ID exceeds uint16 range
    sample = np.fromfile(str(train_path), dtype=np.uint32, count=min(100000, n_tokens_u32))
    max_id = int(sample.max())

    if max_id >= 65536:
        # Must be uint32 data (token IDs exceed uint16 range)
        # Scan full file for true max to determine vocab_size
        full_data = np.fromfile(str(train_path), dtype=np.uint32)
        max_id = int(full_data.max())
        # Common vocab sizes: 100277 (cl100k_base), 50257 (gpt2)
        if max_id < 100277:
            vocab_size = 100277
        else:
            vocab_size = max_id + 1
        return "uint32", vocab_size
    else:
        # Likely uint16 / GPT-2 BPE
        return "uint16", 50257


def run_train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data — detect format first so we know vocab_size for model construction
    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    if not train_path.exists():
        print(f"ERROR: Training data not found at {train_path}")
        sys.exit(1)

    dtype, vocab_size = detect_data_format(data_dir)

    print(f"Phase 3c: Convergence Validation")
    print(f"  arch={args.arch}, width={args.width}, depth={args.depth}")
    print(f"  scheme={args.scheme}, lr={args.lr}")
    print(f"  device={device}, seed={args.seed}")
    print(f"  steps={args.max_steps}, eval_interval={args.eval_interval}")
    print(f"  data={args.data_dir}, dtype={dtype}, vocab_size={vocab_size}")

    model, config, n_params = build_model(
        args.arch, args.width, args.scheme, vocab_size, device, depth=args.depth,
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

    train_dataset = TokenDataset(train_path, seq_len=args.seq_len, dtype=dtype)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=TokenCollator(), num_workers=2,
        pin_memory=torch.cuda.is_available(), drop_last=True,
    )

    # Eval loader (if val set exists)
    eval_loader = None
    if val_path.exists():
        val_dataset = TokenDataset(val_path, seq_len=args.seq_len, dtype=dtype)
        eval_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=TokenCollator(), num_workers=2,
            pin_memory=torch.cuda.is_available(), drop_last=True,
        )

    # Training loop
    losses = []
    eval_checkpoints = {}  # step -> eval_loss
    data_iter = iter(train_loader)
    random_baseline = math.log(vocab_size)

    grad_accum = getattr(args, "grad_accum", 1)

    for step in range(args.max_steps):
        optimizer.zero_grad()
        step_loss = 0.0

        for accum_step in range(grad_accum):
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

        # Eval at checkpoints
        if (step + 1) % args.eval_interval == 0 or step + 1 == args.max_steps:
            if eval_loader is not None:
                eval_loss = evaluate(model, eval_loader, device)
                eval_checkpoints[step + 1] = eval_loss
                print(f"  step {step + 1:5d}  eval_loss={eval_loss:.4f}")
            else:
                # Use running mean of last 200 train steps as proxy
                window = min(200, len(losses))
                train_mean = sum(losses[-window:]) / window
                eval_checkpoints[step + 1] = train_mean

    # Analysis
    final_loss = losses[-1] if losses else float("nan")
    diverged = math.isnan(final_loss) or math.isinf(final_loss) or final_loss > 100
    relative_improvement = (random_baseline - final_loss) / random_baseline if not diverged else 0.0
    spike_count, spike_steps = detect_spikes(losses)

    # Final eval
    final_eval_loss = None
    if eval_loader is not None and not diverged:
        final_eval_loss = evaluate(model, eval_loader, device)
        print(f"\n  Final eval loss: {final_eval_loss:.4f}")

    print(f"\n  Final train loss: {final_loss:.4f}")
    print(f"  Baseline:         {random_baseline:.4f}")
    print(f"  Rel. improve:     {relative_improvement:.4f}")
    print(f"  Diverged:         {diverged}")
    print(f"  Spikes:           {spike_count}")
    print(f"  Eval checkpoints: {len(eval_checkpoints)}")

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    effective_batch = args.batch_size * grad_accum
    batch_suffix = f"_b{effective_batch}" if effective_batch != 64 else ""
    fname = f"{args.arch}_d{args.depth}_w{args.width}{batch_suffix}_{args.scheme}_lr{args.lr}_s{args.max_steps}.json"
    out_path = output_dir / fname

    results = {
        "config": {
            "phase": "3c",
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
        description="Phase 3c: Convergence validation of width transfer",
    )
    parser.add_argument("--arch", type=str, required=True, choices=ARCHS)
    parser.add_argument("--width", type=int, required=True, choices=WIDTHS)
    parser.add_argument("--depth", type=int, default=DEPTH,
                        help="Number of layers (default 16). Used for depth-frontier runs.")
    parser.add_argument("--scheme", type=str, required=True, choices=SCHEMES)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data/wikitext103")
    parser.add_argument("--output-dir", type=str, default="results/phase3c_v2_fixedsched")
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=500,
                        help="Evaluate every N steps")
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="Gradient accumulation steps (effective batch = batch_size * grad_accum)")

    args = parser.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
