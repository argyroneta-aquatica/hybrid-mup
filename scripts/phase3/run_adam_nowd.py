"""Adam without weight decay: ablation to isolate normalization vs WD.

If LR transfer holds with Adam (no WD), then Adam's g/√v normalization
is sufficient — weight decay is not the mechanism.

Usage:
    python scripts/phase3/run_adam_nowd.py --arch HHHH --width 256 --lr 1.0 --data-dir data/wikitext103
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

ARCHS = ("HHHH", "MHMH", "MM")
WIDTHS = (256, 1024)
DEPTH = 16
SCHEME = "mup_naive"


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


def build_model(arch, width, vocab_size, device):
    if arch in PHASE2A_ARCHS:
        config = build_phase2a_model_config(
            arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
            depth_scaling=False, ssm_split_projections=False,
        )
    elif arch in PHASE2B_ARCHS:
        config = build_phase2b_model_config(
            arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
            depth_scaling=False, hybrid_mode="parallel", hybrid_merge="add",
            ssm_split_projections=False,
        )
    else:
        raise ValueError(f"Unknown arch '{arch}'")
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

    print(f"Adam No-WD Ablation")
    print(f"  arch={args.arch}, width={args.width}, depth={DEPTH}")
    print(f"  lr={args.lr}, weight_decay={args.weight_decay}")
    print(f"  device={device}, seed={args.seed}, steps={args.max_steps}")

    model, config, n_params = build_model(args.arch, args.width, vocab_size, device)
    model.train()
    print(f"  Parameters: {n_params:,}")

    # Build param groups from naive muP, then override weight_decay
    # Only override groups that originally have WD > 0 (weight matrices).
    # Preserve WD=0 for biases and norms (standard practice).
    param_groups = build_param_groups(model, SCHEME, args.lr, config)
    for pg in param_groups:
        if pg.get("weight_decay", 0) > 0:
            pg["weight_decay"] = args.weight_decay
        # WD=0 groups (biases, norms) remain at 0 regardless

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=args.warmup_steps,
        max_steps=args.max_steps, min_lr=1e-6,
    )

    dataset = TokenDataset(train_path, seq_len=128, dtype=dtype)
    loader = DataLoader(dataset, batch_size=64, shuffle=True,
                        collate_fn=TokenCollator(), num_workers=2,
                        pin_memory=torch.cuda.is_available(), drop_last=True)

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
            print(f"  step {step:5d}  loss={loss_val:.4f}")

    final_loss = losses[-1] if losses else float("nan")
    diverged = math.isnan(final_loss) or math.isinf(final_loss) or final_loss > 100

    print(f"\n  Final loss: {final_loss:.4f}, Diverged: {diverged}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wd_tag = f"wd{args.weight_decay}" if args.weight_decay > 0 else "nowd"
    fname = f"{args.arch}_d{DEPTH}_w{args.width}_{SCHEME}_lr{args.lr}_{wd_tag}.json"
    out_path = output_dir / fname

    results = {
        "config": {
            "phase": "adam_nowd_ablation",
            "arch": args.arch,
            "depth": DEPTH,
            "width": args.width,
            "scheme": SCHEME,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "vocab_size": vocab_size,
            "max_steps": args.max_steps,
            "n_params": n_params,
        },
        "losses": losses,
        "final_loss": final_loss,
        "diverged": diverged,
        "actual_steps": len(losses),
    }

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Adam no-WD ablation")
    parser.add_argument("--arch", type=str, required=True, choices=ARCHS)
    parser.add_argument("--width", type=int, required=True, choices=WIDTHS)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--weight-decay", type=float, default=0.0,
                        help="Weight decay (0.0 for no WD, 0.1 for standard)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--data-dir", type=str, default="data/wikitext103")
    parser.add_argument("--output-dir", type=str, default="results/adam_nowd")

    args = parser.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
