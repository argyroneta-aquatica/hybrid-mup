"""SGD optimizer check: verify whether naive μP LR transfer breaks under SGD.

Hypothesis: naive μP's LR transfer works under Adam because Adam's per-parameter
normalization compensates for width-dependent activation growth. Under SGD, the
raw gradient scale matters, so transfer should fail.

Grid: 2 archs × 2 widths × 2 optimizers × 7 LRs = 56 configs
Compared against AdamW baseline at the same configs.

Usage:
    .venv/bin/python scripts/phase3/run_sgd_check.py \
        --arch HHHH --width 256 --optimizer sgd --lr 0.01 --data-dir data/wikitext103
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

ARCHS = ("HHHH", "MHMH", "MM", "MTMT", "TT")
WIDTHS = (128, 256, 512, 1024, 2048)
DEPTH = 16
DEFAULT_SCHEME = "mup_naive"
# Wider LR range: SGD typically needs much lower LR than Adam
LRS_SGD = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
LRS_ADAM = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)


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


def evaluate(model, eval_loader, device):
    """Mean loss on the held-out set.

    Absent from this runner until now, which is why the whole optimizer-ablation
    family (results/sgd_check, exp019_*, comments_optimizers) reports final_loss
    only. Section 3 defines the transfer gap on VALIDATION loss, so any gap quoted
    from those runs is on the wrong field; see review/DECISIONS.md D-3.
    """
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            targets = batch["targets"].to(device)
            total += model(input_ids, targets=targets)["loss"].item()
            n += 1
    model.train()
    return total / n if n else float("nan")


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
            depth_scaling=False, hybrid_mode="parallel", hybrid_merge="add",
            ssm_split_projections=use_split,
        )
    else:
        raise ValueError(f"Unknown arch '{arch}'")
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

    grad_accum = args.grad_accum_steps
    effective_batch = args.batch_size * grad_accum

    scheme = getattr(args, "scheme", DEFAULT_SCHEME)
    # The historical name carries no seed, so a second seed in the same output
    # directory used to overwrite the first without saying so. Every launcher
    # written before this used seed 42, so tagging only the others keeps those
    # results addressable and their skip-if-exists checks working.
    seed_tag = "" if args.seed == 42 else f"_s{args.seed}"
    vank_tag = "_vank" if getattr(args, "vankadara_faithful", False) else ""
    fname = (f"{args.arch}_d{DEPTH}_w{args.width}_{scheme}{vank_tag}"
             f"_{args.optimizer}_lr{args.lr}{seed_tag}.json")
    out_path = Path(args.output_dir) / fname
    # Step count is not in the name either, and 2k and 20k runs of the same cell
    # are kept in separate directories rather than distinguished here. Checked
    # BEFORE training, so a collision costs nothing instead of a full run.
    if out_path.exists() and not args.overwrite:
        print(f"REFUSING to overwrite existing result: {out_path}")
        print("  Pass --overwrite to replace it, or use a different --output-dir.")
        print("  Note the filename encodes neither step count nor (for seed 42)")
        print("  the seed, so a differing run can land on the same name.")
        sys.exit(1)

    print(f"SGD Check: optimizer={args.optimizer}")
    print(f"  arch={args.arch}, width={args.width}, depth={DEPTH}")
    print(f"  scheme={scheme}, lr={args.lr}, seed={args.seed}")
    print(f"  device={device}, steps={args.max_steps}")
    if grad_accum > 1:
        print(f"  micro_batch={args.batch_size}, grad_accum={grad_accum}, effective_batch={effective_batch}")

    model, config, n_params = build_model(
        args.arch, args.width, scheme, vocab_size, device,
    )
    model.train()
    print(f"  Parameters: {n_params:,}")

    # Build param groups with μP LR scaling
    param_groups = build_param_groups(
        model, scheme, args.lr, config,
        vankadara_faithful=getattr(args, "vankadara_faithful", False),
        n_u_ref=getattr(args, "n_u_ref", 512),
    )

    # Create optimizer
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    elif args.optimizer == "adam_no_momentum":
        # Adam with beta1=0 (no momentum, keeps adaptive LR)
        optimizer = torch.optim.AdamW(param_groups, betas=(0.0, 0.95), weight_decay=0.0)
    elif args.optimizer == "sgd":
        # SGD with momentum
        optimizer = torch.optim.SGD(param_groups, momentum=0.9)
    elif args.optimizer == "sgd_no_momentum":
        # Plain SGD — matches Vankadara et al.'s exact setting
        optimizer = torch.optim.SGD(param_groups, momentum=0.0)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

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
    val_path = data_dir / "val.bin"
    if val_path.exists():
        eval_loader = DataLoader(
            TokenDataset(val_path, seq_len=args.seq_len, dtype=dtype),
            batch_size=args.batch_size, shuffle=False,
            collate_fn=TokenCollator(), num_workers=2,
            pin_memory=torch.cuda.is_available(), drop_last=True,
        )

    losses = []
    data_iter = iter(train_loader)
    random_baseline = math.log(vocab_size)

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

        if not args.no_grad_clip:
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

    final_loss = losses[-1] if losses else float("nan")
    diverged = math.isnan(final_loss) or math.isinf(final_loss) or final_loss > 100
    relative_improvement = (random_baseline - final_loss) / random_baseline if not diverged else 0.0

    final_eval_loss = None
    if eval_loader is not None and not diverged:
        final_eval_loss = evaluate(model, eval_loader, device)

    print(f"\n  Final train loss: {final_loss:.4f}")
    if final_eval_loss is not None:
        print(f"  Final eval loss:  {final_eval_loss:.4f}")
    print(f"  Diverged:   {diverged}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "config": {
            "phase": "sgd_check",
            "arch": args.arch,
            "depth": DEPTH,
            "width": args.width,
            "scheme": scheme,
            "optimizer": args.optimizer,
            "lr": args.lr,
            "seed": args.seed,
            "vocab_size": vocab_size,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "grad_accum_steps": grad_accum,
            "effective_batch_size": effective_batch,
            "grad_clip": not args.no_grad_clip,
            "vankadara_faithful": getattr(args, "vankadara_faithful", False),
            "n_u_ref": getattr(args, "n_u_ref", 512) if getattr(args, "vankadara_faithful", False) else None,
            "max_steps": args.max_steps,
            "warmup_steps": args.warmup_steps,
            "n_params": n_params,
            "n_layers": config.n_layers,
            "d_model": config.d_model,
        },
        "losses": losses,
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
    parser = argparse.ArgumentParser(description="SGD vs Adam LR transfer check")
    parser.add_argument("--arch", type=str, required=True, choices=ARCHS)
    parser.add_argument("--width", type=int, required=True, choices=WIDTHS)
    parser.add_argument("--optimizer", type=str, required=True,
                        choices=("sgd", "adamw", "adam_no_momentum", "sgd_no_momentum"))
    parser.add_argument("--scheme", type=str, default=DEFAULT_SCHEME,
                        choices=("sp", "mup_naive", "mup_sgd", "mup_flat", "mup_blockwise"))
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--data-dir", type=str, default="data/wikitext103")
    parser.add_argument("--output-dir", type=str, default="results/sgd_check")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing result file instead of refusing.")
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="Gradient accumulation steps (effective batch = batch_size * grad_accum_steps)")
    parser.add_argument("--no-grad-clip", action="store_true",
                        help="Disable gradient clipping (to match Vankadara et al. setup exactly)")
    parser.add_argument("--vankadara-faithful", action="store_true",
                        help="Use Vankadara et al. 2024 Table 1 exact Theta-scalings "
                             "for mup_blockwise (η_A=Θ(N_u), η_B=Θ(1/√N_u), η_C=Θ(1/(N_x√N_u))) "
                             "anchored at --n-u-ref. Only affects mup_blockwise scheme.")
    parser.add_argument("--n-u-ref", type=int, default=512,
                        help="Reference N_u for Vankadara anchoring (default 512, d=256 × expand=2)")

    args = parser.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
