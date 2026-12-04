"""Vankadara et al. 2024 Figure 3 exact reproduction runner.

Matches their reported setup as closely as possible:
  - 3 Mamba blocks (pattern MMM)
  - Nu (d_inner) = 16 × Nx (d_state), scaled together with width
  - WikiText-103, 20k iterations, single-epoch style
  - Plain SGD (no momentum, no weight decay, no gradient clipping)
  - Tokenizer: we use tiktoken cl100k_base (closest available)

Unlike our default pipeline, this runner lets --d-state override the
WIDTH_TABLE default of 16 so we can reproduce their Nu/Nx = 16 regime.

Usage:
    python scripts/phase3/run_vankadara_fig3_exact.py \\
        --scheme mup_naive --lr 1.0 \\
        --d-model 256 --d-state 32 \\
        --max-steps 20000 \\
        --data-dir data/wikitext103

At each reference width, set d-state = d-inner/16 (with our ssm_expand=2,
that means d-state = d_model/8):
    d_model=128  → d_inner=256  → d_state=16
    d_model=256  → d_inner=512  → d_state=32
    d_model=512  → d_inner=1024 → d_state=64
    d_model=1024 → d_inner=2048 → d_state=128
    d_model=2048 → d_inner=4096 → d_state=256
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
from model.config import ModelConfig
from data.collator import TokenCollator
from data.dataset import TokenDataset
from parameterization.schemes import apply_parameterization, build_param_groups
from training.scheduler import CosineWarmupScheduler
from utils.seed import set_seed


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


def build_vankadara_config(
    d_model: int,
    d_state: int,
    vocab_size: int,
    depth: int = 3,
    ssm_expand: int = 2,
) -> ModelConfig:
    """Build a 3-block Mamba config matching Vankadara Figure 3 setup."""
    layer_pattern = "M" * depth
    return ModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        layer_pattern=layer_pattern,
        n_heads=max(1, d_model // 32),   # not used (no Transformer blocks)
        d_ffn=d_model * 4,                # not used (no FFN)
        ssm_d_state=d_state,
        ssm_expand=ssm_expand,
        tie_embeddings=False,
    )


def run_train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.bin"
    if not train_path.exists():
        print(f"ERROR: Training data not found at {train_path}")
        sys.exit(1)

    dtype, vocab_size = detect_data_format(data_dir)

    d_inner = args.d_model * args.ssm_expand
    print(f"Vankadara Figure 3 Exact Reproduction")
    print(f"  depth={args.depth}, d_model={args.d_model}, d_inner(Nu)={d_inner}")
    print(f"  d_state(Nx)={args.d_state}, Nu/Nx={d_inner/args.d_state:.1f}")
    print(f"  scheme={args.scheme}, optimizer=sgd_no_momentum, lr={args.lr}")
    print(f"  steps={args.max_steps}, warmup={args.warmup_steps}, grad_clip={not args.no_grad_clip}")
    print(f"  vocab_size={vocab_size}, seq_len={args.seq_len}, batch={args.batch_size}")

    # Build config with custom d_state
    use_split = args.scheme == "mup_blockwise"
    config = build_vankadara_config(
        d_model=args.d_model,
        d_state=args.d_state,
        vocab_size=vocab_size,
        depth=args.depth,
        ssm_expand=args.ssm_expand,
    )
    # Mamba block will pick up the d_state from config; split_projections toggled
    config.ssm_split_projections = use_split

    model = HybridLM(config).to(device)
    apply_parameterization(model, args.scheme, config)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    # Param groups — include vankadara_faithful flag if requested
    param_groups = build_param_groups(
        model, args.scheme, args.lr, config,
        vankadara_faithful=args.vankadara_faithful,
        n_u_ref=args.n_u_ref,
    )

    # Optimizer — plain SGD, no momentum, no WD (matching Vankadara)
    optimizer = torch.optim.SGD(param_groups, momentum=0.0)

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

    model.train()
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
        if not args.no_grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        losses.append(loss_val)

        if math.isnan(loss_val) or math.isinf(loss_val) or loss_val > 100:
            print(f"  Diverged at step {step}: loss={loss_val}")
            break

        if step % 500 == 0:
            print(f"  step {step:5d}  loss={loss_val:.4f}")

    final_loss = losses[-1] if losses else float("nan")
    diverged = math.isnan(final_loss) or math.isinf(final_loss) or final_loss > 100
    relative_improvement = (random_baseline - final_loss) / random_baseline if not diverged else 0.0

    print(f"\n  Final loss: {final_loss:.4f}  (random baseline: {random_baseline:.4f})")
    print(f"  Diverged:   {diverged}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vank_tag = "_vank" if args.vankadara_faithful else ""
    fname = (
        f"MMM_d{args.depth}_w{args.d_model}_nx{args.d_state}"
        f"_{args.scheme}{vank_tag}_sgd_no_momentum_lr{args.lr}.json"
    )
    out_path = output_dir / fname

    results = {
        "config": {
            "phase": "vankadara_fig3_exact",
            "depth": args.depth,
            "d_model": args.d_model,
            "d_inner": d_inner,
            "d_state": args.d_state,
            "Nu_over_Nx": d_inner / args.d_state,
            "scheme": args.scheme,
            "vankadara_faithful": args.vankadara_faithful,
            "n_u_ref": args.n_u_ref if args.vankadara_faithful else None,
            "optimizer": "sgd_no_momentum",
            "lr": args.lr,
            "grad_clip": not args.no_grad_clip,
            "seed": args.seed,
            "vocab_size": vocab_size,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "warmup_steps": args.warmup_steps,
            "n_params": n_params,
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
    parser = argparse.ArgumentParser(description="Vankadara Figure 3 exact reproduction")
    parser.add_argument("--scheme", type=str, required=True,
                        choices=("sp", "mup_naive", "mup_blockwise"))
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--d-model", type=int, required=True)
    parser.add_argument("--d-state", type=int, required=True,
                        help="SSM state dim Nx. For Vankadara's Nu/Nx=16 with expand=2: d-state = d-model/8")
    parser.add_argument("--depth", type=int, default=3, help="Number of Mamba blocks (Vankadara: 3)")
    parser.add_argument("--ssm-expand", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--data-dir", type=str, default="data/wikitext103")
    parser.add_argument("--output-dir", type=str, default="results/vankadara_fig3_exact")
    parser.add_argument("--no-grad-clip", action="store_true",
                        help="Disable gradient clipping (match Vankadara's unstated default)")
    parser.add_argument("--vankadara-faithful", action="store_true",
                        help="Use the exact Table 1 Theta-scalings (only affects mup_blockwise)")
    parser.add_argument("--n-u-ref", type=int, default=512,
                        help="Reference N_u for Vankadara anchoring")

    args = parser.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
