"""Multi-seed validation: confirm LR=1.0 optimality is not seed-dependent.

Runs key configs at 3 seeds to provide error bars on the transfer result.

Usage:
    python scripts/phase3/run_multiseed.py --arch HHHH --width 256 --scheme mup_naive --lr 1.0 --seed 42
    python scripts/phase3/run_multiseed.py --arch MHMH --width 1024 --scheme mup_naive --lr 0.3 --seed 123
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

# Superset of what the multiseed sweeps need: the §D.2 pilot uses HHHH/MHMH ×
# {256,1024}; the production sweep (slurm_multiseed_production.sh) adds MTMT and
# width 512. The build_model dispatch already supports all of these (MTMT is in
# PHASE2A_ARCHS, HHHH/MHMH in PHASE2B_ARCHS, and width is a free int), so these
# argparse choices were the ONLY thing rejecting the production grid (36/54 tasks
# errored on `--width 512` / `--arch MTMT` before this widening).
ARCHS = ("HHHH", "MHMH", "MTMT")
# 2048 (= MHMH 1.24B) added for the multi-seed 1B/20k sweep.
# build_model already dispatches any width via WIDTH_TABLE; this argparse choice
# was the only gate (same reason 512/MTMT were widened above). Needs a 96GB
# GPU at w=2048 (A6000 Pro / A100) — the 48GB A6000 OOMs.
WIDTHS = (256, 512, 1024, 2048)
SCHEMES = ("mup_naive",)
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
        vocab_size = 100277 if max_id < 100277 else max_id + 1
        return "uint32", vocab_size
    else:
        return "uint16", 50257


def build_model(arch, width, scheme, vocab_size, device):
    use_split = scheme in ("mup_blockwise", "mup_blockwise_faithful")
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

    print(f"Multi-seed Validation")
    print(f"  arch={args.arch}, width={args.width}, depth={DEPTH}")
    print(f"  scheme={args.scheme}, lr={args.lr}, seed={args.seed}")
    print(f"  device={device}, steps={args.max_steps}")
    print(f"  data={args.data_dir}, dtype={dtype}, vocab_size={vocab_size}")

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

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{args.arch}_d{DEPTH}_w{args.width}_{args.scheme}_lr{args.lr}_seed{args.seed}{args.out_suffix}.json"
    out_path = output_dir / fname

    def build_results(final_loss, diverged, final_eval_loss, complete):
        rel = (random_baseline - final_loss) / random_baseline if not diverged else 0.0
        return {
            "config": {
                "phase": "multiseed",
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
                "eval_interval": args.eval_interval,
                "n_params": n_params,
                "n_layers": config.n_layers,
                "d_model": config.d_model,
                "data_dir": str(args.data_dir),
            },
            "losses": losses,
            "eval_checkpoints": {str(k): v for k, v in eval_checkpoints.items()},
            "final_loss": final_loss,
            "final_eval_loss": final_eval_loss,
            "random_baseline": random_baseline,
            "relative_improvement": rel,
            "diverged": diverged,
            "actual_steps": len(losses),
            "complete": complete,
        }

    def write_results(payload):
        # atomic: a preempted/OOM-killed job must never leave a truncated JSON
        # that the skip-guard would then treat as a finished cell.
        tmp = out_path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        tmp.replace(out_path)

    for step in range(args.max_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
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
            print(f"  step {step:5d}  loss={loss_val:.4f}")

        if (step + 1) % args.eval_interval == 0 or step + 1 == args.max_steps:
            if eval_loader is not None:
                eval_loss = evaluate(model, eval_loader, device)
                eval_checkpoints[step + 1] = eval_loss
                print(f"  step {step + 1:5d}  eval_loss={eval_loss:.4f}", flush=True)
                # Periodic partial save: long-horizon runs (60k+) must not lose
                # everything to a preemption/timeout at step 59k.
                write_results(build_results(losses[-1], False, eval_loss, complete=False))

    final_loss = losses[-1] if losses else float("nan")
    diverged = math.isnan(final_loss) or math.isinf(final_loss) or final_loss > 100
    relative_improvement = (random_baseline - final_loss) / random_baseline if not diverged else 0.0

    final_eval_loss = None
    if eval_loader is not None and not diverged:
        final_eval_loss = evaluate(model, eval_loader, device)

    print(f"\n  Final train loss: {final_loss:.4f}")
    if final_eval_loss:
        print(f"  Final eval loss:  {final_eval_loss:.4f}")
    print(f"  Diverged:         {diverged}")

    write_results(build_results(final_loss, diverged, final_eval_loss, complete=True))
    print(f"  Results saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-seed validation")
    parser.add_argument("--arch", type=str, required=True, choices=ARCHS)
    parser.add_argument("--width", type=int, required=True, choices=WIDTHS)
    parser.add_argument("--scheme", type=str, default="mup_naive", choices=SCHEMES)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--data-dir", type=str, default="data/wikitext103")
    parser.add_argument("--output-dir", type=str, default="results/multiseed")
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=500)
    # Horizon-tagged filenames. Default "" preserves every existing result name;
    # long-horizon sweeps pass e.g. --out-suffix _st60000 so a 60k run can never
    # overwrite the 20k cell at the same (arch,width,lr,seed) — the exact
    # collision that clobbered the 2k optimizer sweep in July.
    parser.add_argument("--out-suffix", type=str, default="")

    args = parser.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
