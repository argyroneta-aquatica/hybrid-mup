"""Serial T:M ratio sweep (App. D).

Tests whether naive μP LR transfer holds across imbalanced *serial*
T:M ratios beyond the existing 50:50 (MTMT) and 1:7 (Jamba) coverage.

We add two intermediate ratio points at depth 16:
  - "M3T1" (75% Mamba, Mamba-first):  unit "MMMT" → MMMTMMMTMMMTMMMT
  - "M1T3" (25% Mamba, Mamba-first):  unit "MTTT" → MTTTMTTTMTTTMTTT

Combined with existing data the ratio coverage becomes:
  TT (0% M)   /  M1T3 (25%)  /  MTMT (50%)
              /  M3T1 (75%)  /  Jamba (87.5%)  /  MM (100%)

The script bypasses arch-unit lookup and accepts an explicit
--layer-pattern string, so no production module is modified.

Usage:
    .venv/bin/python scripts/comments/serial_ratio/run.py \\
        --pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT \\
        --width 256 --scheme mup_naive --lr 1.0 \\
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

from model.config import ModelConfig
from model.hybrid_lm import HybridLM
from data.collator import TokenCollator
from data.dataset import TokenDataset
from parameterization.config_builder import WIDTH_TABLE
from parameterization.schemes import apply_parameterization, build_param_groups
from training.scheduler import CosineWarmupScheduler
from utils.seed import set_seed

DEPTH = 16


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


def build_model(layer_pattern, width, scheme, vocab_size, device):
    if width not in WIDTH_TABLE:
        raise ValueError(f"width must be one of {sorted(WIDTH_TABLE)}, got {width}")
    if len(layer_pattern) != DEPTH:
        raise ValueError(f"layer_pattern length {len(layer_pattern)} != depth {DEPTH}")
    d_model, n_heads, d_ffn, ssm_d_state = WIDTH_TABLE[width]
    use_split = scheme in ("mup_blockwise", "mup_blockwise_faithful")
    config = ModelConfig(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_heads,
        d_ffn=d_ffn,
        vocab_size=vocab_size,
        max_seq_len=256,
        tie_embeddings=False,
        layer_pattern=layer_pattern,
        depth_scaling=False,
        ssm_d_state=ssm_d_state,
        ssm_d_conv=4,
        ssm_expand=2,
        ssm_split_projections=use_split,
        dropout=0.0,
        attn_dropout=0.0,
    )
    model = HybridLM(config).to(device)
    apply_parameterization(model, scheme, config)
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

    print(f"Comments #28 (extended): serial T:M ratio sweep")
    print(f"  pattern_name={args.pattern_name} layer_pattern={args.layer_pattern}")
    print(f"  width={args.width} depth={DEPTH} scheme={args.scheme} lr={args.lr}")
    print(f"  device={device} seed={args.seed} steps={args.max_steps}")

    model, config, n_params = build_model(
        args.layer_pattern, args.width, args.scheme, vocab_size, device,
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

    losses = []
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
    relative_improvement = (
        (random_baseline - final_loss) / random_baseline if not diverged else 0.0
    )
    print(f"\n  Final loss: {final_loss:.4f}  diverged={diverged}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = (
        f"{args.pattern_name}_d{DEPTH}_w{args.width}_{args.scheme}"
        f"_lr{args.lr:g}_s{args.seed}.json"
    )
    out_path = output_dir / fname
    results = {
        "config": {
            "experiment": "comments_serial_ratio",
            "pattern_name": args.pattern_name,
            "layer_pattern": args.layer_pattern,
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
        },
        "losses": losses,
        "final_loss": final_loss,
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
        description="Comments #28 (extended): serial T:M ratio sweep"
    )
    parser.add_argument("--pattern-name", type=str, required=True,
                        help="Short name for output file, e.g. M3T1, M1T3")
    parser.add_argument("--layer-pattern", type=str, required=True,
                        help="Full layer pattern string (length must = depth=16)")
    parser.add_argument("--width", type=int, required=True,
                        choices=sorted(WIDTH_TABLE.keys()))
    parser.add_argument("--scheme", type=str, required=True,
                        choices=("sp", "mup_naive", "mup_blockwise",
                                 "mup_blockwise_faithful"))
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--data-dir", type=str, default="data/wikitext2",
                        help="Default WikiText-2 to match tab:serial_ratio's "
                             "TT/MTMT/MM/Jamba reference rows (vocab 50257).")
    parser.add_argument("--output-dir", type=str,
                        default="results/comments_serial_ratio")
    parser.add_argument("--warmup-steps", type=int, default=100,
                        help="Default 100 to match the warmup used for the "
                             "TT/MTMT/MM/Jamba reference rows in tab:serial_ratio.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    args = parser.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
