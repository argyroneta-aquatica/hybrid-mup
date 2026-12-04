"""Gradient clipping ablation (App. D).

Tests whether the LR transfer claim depends on `grad_clip=1.0`. Varies the
clipping threshold (or removes it entirely) at 2 widths and 3 LRs around the
naive μP optimum, mirroring the headline transfer experiment otherwise.

Usage:
    .venv/bin/python scripts/comments/grad_clip/run.py \\
        --arch MHMH --width 256 --lr 1.0 --grad-clip 1.0 \\
        --data-dir data/wikitext103
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.hybrid_lm import HybridLM
from data.collator import TokenCollator
from data.dataset import TokenDataset
from parameterization.config_builder import build_phase2b_model_config
from parameterization.schemes import apply_parameterization, build_param_groups
from training.scheduler import CosineWarmupScheduler
from utils.seed import set_seed

DEPTH = 16
SCHEME = "mup_naive"


def detect_data_format(data_dir: Path) -> tuple[str, int]:
    for meta_name in ("meta.json", "train.meta.json"):
        meta_path = data_dir / meta_name
        if meta_path.exists():
            meta = json.load(open(meta_path))
            return meta.get("dtype", "uint16"), meta.get("vocab_size", 50257)
    train_path = data_dir / "train.bin"
    sample = np.fromfile(str(train_path), dtype=np.uint32, count=100000)
    if int(sample.max()) >= 65536:
        return "uint32", 100277
    return "uint16", 50257


def build_model(arch, width, vocab_size, device):
    config = build_phase2b_model_config(
        arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
        depth_scaling=False, hybrid_mode="parallel", hybrid_merge="add",
        ssm_split_projections=False,
    )
    model = HybridLM(config).to(device)
    apply_parameterization(model, SCHEME, config)
    n_params = sum(p.numel() for p in model.parameters())
    return model, config, n_params


def run_train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.bin"
    if not train_path.exists():
        print(f"ERROR: Training data not found at {train_path}")
        sys.exit(1)

    dtype, vocab_size = detect_data_format(data_dir)
    clip_disabled = args.grad_clip <= 0

    print(f"Comments #33: Gradient clipping ablation")
    print(f"  arch={args.arch} width={args.width} depth={DEPTH} scheme={SCHEME}")
    print(f"  lr={args.lr} grad_clip={'OFF' if clip_disabled else args.grad_clip}")
    print(f"  device={device} seed={args.seed} steps={args.max_steps}")

    model, config, n_params = build_model(args.arch, args.width, vocab_size, device)
    model.train()
    print(f"  Parameters: {n_params:,}")

    param_groups = build_param_groups(model, SCHEME, args.lr, config)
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

    losses = []
    grad_norms = []
    data_iter = iter(train_loader)
    random_baseline = math.log(vocab_size)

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

        if clip_disabled:
            # Compute the unclipped grad norm purely for logging.
            total = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total += float(p.grad.detach().pow(2).sum().item())
            grad_norm = math.sqrt(total)
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip
            ).item())

        optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        losses.append(loss_val)
        grad_norms.append(grad_norm)

        if math.isnan(loss_val) or math.isinf(loss_val) or loss_val > 100:
            print(f"  Diverged at step {step}: loss={loss_val} grad_norm={grad_norm:.3f}")
            break

        if step % 100 == 0:
            print(f"  step {step:5d}  loss={loss_val:.4f}  grad_norm={grad_norm:.3f}")

    final_loss = losses[-1] if losses else float("nan")
    diverged = math.isnan(final_loss) or math.isinf(final_loss) or final_loss > 100
    relative_improvement = (random_baseline - final_loss) / random_baseline if not diverged else 0.0
    max_grad = max(grad_norms) if grad_norms else float("nan")
    mean_grad = sum(grad_norms) / len(grad_norms) if grad_norms else float("nan")

    print(f"\n  Final loss:    {final_loss:.4f}")
    print(f"  Diverged:      {diverged}")
    print(f"  Max grad-norm: {max_grad:.3f}")
    print(f"  Mean grad-norm:{mean_grad:.3f}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clip_tag = "off" if clip_disabled else f"{args.grad_clip:g}"
    fname = f"{args.arch}_d{DEPTH}_w{args.width}_lr{args.lr:g}_clip{clip_tag}_s{args.seed}.json"
    out_path = output_dir / fname

    results = {
        "config": {
            "experiment": "comments_grad_clip",
            "arch": args.arch,
            "depth": DEPTH,
            "width": args.width,
            "scheme": SCHEME,
            "lr": args.lr,
            "grad_clip": args.grad_clip,
            "grad_clip_disabled": clip_disabled,
            "seed": args.seed,
            "vocab_size": vocab_size,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "warmup_steps": args.warmup_steps,
            "n_params": n_params,
            "n_layers": config.n_layers,
            "d_model": config.d_model,
        },
        "losses": losses,
        "grad_norms": grad_norms,
        "final_loss": final_loss,
        "max_grad_norm": max_grad,
        "mean_grad_norm": mean_grad,
        "random_baseline": random_baseline,
        "relative_improvement": relative_improvement,
        "diverged": diverged,
        "actual_steps": len(losses),
    }

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Comments #33: gradient clipping ablation")
    parser.add_argument("--arch", type=str, default="MHMH")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--grad-clip", type=float, required=True,
                        help="Threshold for clip_grad_norm_; <=0 disables clipping.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--data-dir", type=str, default="data/wikitext103")
    parser.add_argument("--output-dir", type=str, default="results/comments_grad_clip")
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    args = parser.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
