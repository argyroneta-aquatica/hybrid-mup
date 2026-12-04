"""Alternative adaptive optimizers (App. E).

Tests whether the LR transfer claim depends specifically on AdamW vs other
adaptive optimizers. Optimizers covered:
  - rmsprop:    torch.optim.RMSprop (built-in; no second-moment debias)
  - adafactor:  via transformers.optimization.Adafactor if available
  - lion:       requires `lion-pytorch` (pip install) — graceful fallback if missing
  - muon:       KellerJordan/Muon, vendored at third_party/muon.py (MIT). Spectral
                (Newton-Schulz orthogonalized) update on 2D matmul weights, with an
                auxiliary AdamW for embeddings / lm_head / scalars / SSM params.
  - sophia:     Liu et al. 2023 SophiaG, vendored at third_party/sophia.py. Diagonal
                second-order; needs a periodic Gauss-Newton-Bartlett Hessian estimate
                (resampled-label backward every HESS_INTERVAL steps).

Each optimizer is run on the standard Phase-3 sweep (3 widths × multiple LRs)
under naive μP.  We use μP-style param groups (so per-component LR scaling is
preserved); only the optimizer family changes.

Framing note for muon: Muon's update is width-invariant by construction (spectral
norm), so its natural LR is NOT the Adam-family μP base_lr — its 2D-hidden group
runs at base_lr directly (no per-coord μP mult), while the auxiliary AdamW keeps
the naive-μP per-group LRs for embed/head/scalars/SSM params. The transfer question
is unchanged: is the *optimal* base_lr width-stable? Sweep base_lr on a
Muon-appropriate grid (≈0.005–0.05), not the AdamW grid.

Usage:
    .venv/bin/python scripts/comments/optimizers/run.py \\
        --arch MHMH --width 256 --lr 1e-3 --optimizer rmsprop \\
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
import torch.nn as nn
import torch.nn.functional as F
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
HESS_INTERVAL = 10  # SophiaG Gauss-Newton-Bartlett Hessian-estimate cadence (official default)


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


def _build_muon_param_groups(model, config, base_lr):
    """Partition params for SingleDeviceMuonWithAuxAdam.

    Muon orthogonalizes only 2D *matmul* weights — identified by nn.Linear module
    identity (NOT ndim==2, which would wrongly capture SSM A_log of shape
    (d_inner, d_state)). The lm_head Linear is excluded (output layer → AdamW, per
    Muon convention). Everything else (embeddings, norms, biases, SSM A_log/D/dt,
    conv1d) goes to the auxiliary AdamW at its naive-μP LR, which we read back from
    build_param_groups so the aux side keeps exact μP scaling.
    """
    from collections import defaultdict

    mup = build_param_groups(model, SCHEME, base_lr, config)
    lr_of, wd_of = {}, {}
    for g in mup:
        for p in g["params"]:
            lr_of[id(p)] = g["lr"]
            wd_of[id(p)] = g.get("weight_decay", 0.0)

    muon_ids = {
        id(mod.weight)
        for _, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and mod is not model.lm_head
    }
    muon_params, adam_params = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (muon_params if id(p) in muon_ids else adam_params).append(p)

    # Muon group: base_lr directly (Muon self-scales with width), no μP per-coord mult.
    groups = [dict(params=muon_params, lr=base_lr, momentum=0.95,
                   weight_decay=0.0, use_muon=True)]
    # Auxiliary AdamW groups, bucketed by the (lr, wd) each param carries under naive μP.
    buckets = defaultdict(list)
    for p in adam_params:
        buckets[(lr_of.get(id(p), base_lr), wd_of.get(id(p), 0.0))].append(p)
    for (lr_v, wd_v), ps in buckets.items():
        groups.append(dict(params=ps, lr=lr_v, betas=(0.9, 0.95), eps=1e-8,
                           weight_decay=wd_v, use_muon=False))
    return groups


def build_optimizer(name: str, model, config, base_lr: float):
    """Return (optimizer, needs_hessian). needs_hessian=True only for SophiaG."""
    name = name.lower()
    if name == "muon":
        from third_party.muon import SingleDeviceMuonWithAuxAdam
        groups = _build_muon_param_groups(model, config, base_lr)
        return SingleDeviceMuonWithAuxAdam(groups), False

    param_groups = build_param_groups(model, SCHEME, base_lr, config)
    if name == "adamw":
        return torch.optim.AdamW(param_groups, betas=(0.9, 0.95)), False
    if name == "rmsprop":
        # RMSprop has no first-moment / no debias; momentum optional.
        # Match Adam's per-coord normalization without the bias correction.
        return torch.optim.RMSprop(param_groups, alpha=0.95, eps=1e-8, momentum=0.9), False
    if name == "adafactor":
        try:
            from transformers.optimization import Adafactor
        except Exception as e:
            raise RuntimeError(
                "Adafactor requires `transformers`; install or pick another optimizer"
            ) from e
        # Plain non-relative-step variant so our per-group lr is honored.
        return Adafactor(
            param_groups, scale_parameter=False, relative_step=False,
            warmup_init=False, beta1=0.9,
        ), False
    if name == "lion":
        try:
            from lion_pytorch import Lion
        except Exception as e:
            raise RuntimeError(
                "Lion requires `pip install lion-pytorch`; install or pick another optimizer"
            ) from e
        return Lion(param_groups, betas=(0.9, 0.99), weight_decay=0.0), False
    if name == "sophia":
        # Diagonal 2nd-order; per-group μP lr honored. betas/rho = official defaults.
        # Hessian is estimated in the training loop (GNB, every HESS_INTERVAL steps).
        from third_party.sophia import SophiaG
        return SophiaG(param_groups, lr=base_lr, betas=(0.965, 0.99), rho=0.04), True
    raise ValueError(f"Unknown optimizer: {name}")


def run_train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # The name carries no step count; 2k and 20k runs are separated by
    # --out-suffix, which a caller can forget. Checked BEFORE training, so a
    # collision costs nothing instead of a full run.
    _out = (Path(args.output_dir) /
            f"{args.arch}_d{DEPTH}_w{args.width}_{args.optimizer}"
            f"_lr{args.lr:g}_s{args.seed}{args.out_suffix}.json")
    if _out.exists() and not args.overwrite:
        print(f"REFUSING to overwrite existing result: {_out}")
        print("  Pass --overwrite to replace it, or set --out-suffix / --output-dir.")
        sys.exit(1)

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.bin"
    if not train_path.exists():
        print(f"ERROR: Training data not found at {train_path}")
        sys.exit(1)

    dtype, vocab_size = detect_data_format(data_dir)

    print(f"Comments #39: Alternative optimizers")
    print(f"  arch={args.arch} width={args.width} depth={DEPTH} scheme={SCHEME}")
    print(f"  optimizer={args.optimizer} lr={args.lr}")
    print(f"  device={device} seed={args.seed} steps={args.max_steps}")

    model, config, n_params = build_model(args.arch, args.width, vocab_size, device)
    model.train()
    print(f"  Parameters: {n_params:,}")

    optimizer, needs_hessian = build_optimizer(args.optimizer, model, config, args.lr)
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

    # Held-out evaluation. Absent until now, which is why every Sophia/Muon gap we
    # report is on training loss while Section 3 defines the transfer gap on
    # validation loss (review/DECISIONS.md D-3).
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
        if needs_hessian:
            optimizer.step(bs=args.batch_size * args.seq_len)
        else:
            optimizer.step()
        scheduler.step()

        # SophiaG: periodic Gauss-Newton-Bartlett diagonal-Hessian estimate.
        # Fresh forward → resample labels from the model's own predictive dist →
        # cross-entropy on those labels → backward → update_hessian (EMA of grad²).
        if needs_hessian and step % HESS_INTERVAL == HESS_INTERVAL - 1:
            logits = model(input_ids)["logits"]
            y_sample = torch.distributions.Categorical(logits=logits).sample()
            loss_h = F.cross_entropy(
                logits.view(-1, logits.size(-1)), y_sample.view(-1), ignore_index=-1
            )
            optimizer.zero_grad()
            loss_h.backward()
            optimizer.update_hessian()
            optimizer.zero_grad()

        loss_val = loss.item()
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
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for batch in eval_loader:
                total += model(batch["input_ids"].to(device),
                               targets=batch["targets"].to(device))["loss"].item()
                n += 1
        model.train()
        final_eval_loss = total / n if n else float("nan")

    print(f"\n  Final train loss: {final_loss:.4f}  diverged={diverged}")
    if final_eval_loss is not None:
        print(f"  Final eval loss:  {final_eval_loss:.4f}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{args.arch}_d{DEPTH}_w{args.width}_{args.optimizer}_lr{args.lr:g}_s{args.seed}{args.out_suffix}.json"
    out_path = output_dir / fname

    results = {
        "config": {
            "experiment": "comments_optimizers",
            "arch": args.arch,
            "depth": DEPTH,
            "width": args.width,
            "scheme": SCHEME,
            "optimizer": args.optimizer,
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
    parser = argparse.ArgumentParser(description="Comments #39: alternative optimizers")
    parser.add_argument("--arch", type=str, default="MHMH")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--optimizer", type=str, required=True,
                        choices=("adamw", "rmsprop", "adafactor", "lion", "muon", "sophia"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--data-dir", type=str, default="data/wikitext103")
    parser.add_argument("--output-dir", type=str, default="results/comments_optimizers")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing result file instead of refusing.")
    parser.add_argument("--out-suffix", type=str, default="",
                        help="appended to the output filename before .json (e.g. "
                             "_st20000). Without it a 20k run writes the SAME name as "
                             "the 2k run at the same (arch,width,opt,lr) and overwrites "
                             "it — the bug that clobbered the 2k sweep on 2026-07-19.")
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    args = parser.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
