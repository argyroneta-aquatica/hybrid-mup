"""FineWeb-Edu Stage 2: Full-scale training with DDP + gradient accumulation.

Trains a production-scale model using the μP-transferred LR (lr=1.0).
Supports multi-GPU via PyTorch DDP.

Usage (single GPU):
    python scripts/fineweb/train_stage2.py --config configs/stage2_mhmh.yaml

Usage (multi-GPU DDP):
    torchrun --nproc_per_node=2 scripts/fineweb/train_stage2.py \
        --config configs/stage2_mhmh.yaml

Usage (SLURM multi-node):
    srun torchrun --nproc_per_node=2 scripts/fineweb/train_stage2.py \
        --config configs/stage2_mhmh.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import yaml

from model.hybrid_lm import HybridLM
from model.config import ModelConfig, TrainConfig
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


def build_model(arch, width, depth, scheme, vocab_size, seq_len):
    if arch in PHASE2A_ARCHS:
        config = build_phase2a_model_config(
            arch=arch, depth=depth, width=width, vocab_size=vocab_size,
            depth_scaling=False, ssm_split_projections=False,
        )
    elif arch in PHASE2B_ARCHS:
        config = build_phase2b_model_config(
            arch=arch, depth=depth, width=width, vocab_size=vocab_size,
            depth_scaling=False, hybrid_mode="parallel", hybrid_merge="add",
            ssm_split_projections=False,
        )
    else:
        raise ValueError(f"Unknown arch '{arch}'")
    if seq_len > config.max_seq_len:
        object.__setattr__(config, "max_seq_len", seq_len)
    return config


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def log(msg):
    if is_main_process():
        print(msg, flush=True)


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


def train(args):
    # --- DDP setup ---
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if world_size > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    set_seed(args.seed + local_rank)

    # --- Data ---
    data_dir = Path(args.data_dir)
    dtype, vocab_size = detect_data_format(data_dir)

    log(f"FineWeb Stage 2 Training")
    log(f"  arch={args.arch}, width={args.width}, depth={args.depth}")
    log(f"  scheme={args.scheme}, base_lr={args.lr}")
    log(f"  seq_len={args.seq_len}, micro_batch={args.micro_batch}, grad_accum={args.grad_accum}")
    log(f"  world_size={world_size}, effective_batch={args.micro_batch * world_size * args.grad_accum}")
    log(f"  tokens/step={args.micro_batch * world_size * args.grad_accum * args.seq_len:,}")
    log(f"  max_steps={args.max_steps}, warmup={args.warmup_steps}")
    log(f"  data={args.data_dir}, dtype={dtype}, vocab_size={vocab_size}")

    # --- Model ---
    config = build_model(args.arch, args.width, args.depth, args.scheme, vocab_size, args.seq_len)
    model = HybridLM(config).to(device)
    apply_parameterization(model, args.scheme, config)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  Parameters: {n_params:,} ({n_params/1e6:.1f}M)")

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    raw_model = model.module if isinstance(model, DDP) else model

    # --- Optimizer ---
    param_groups = build_param_groups(raw_model, args.scheme, args.lr, config)
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=args.warmup_steps,
        max_steps=args.max_steps, min_lr=args.min_lr,
    )

    # --- Resume ---
    start_step = 0
    resume_path = getattr(args, "resume_from", None)
    if resume_path == "auto":
        ckpt_dir = Path(args.output_dir) / "checkpoints"
        if ckpt_dir.exists():
            ckpts = sorted(ckpt_dir.glob("step_*.pt"),
                           key=lambda p: int(p.stem.split("_")[1]))
            if ckpts:
                resume_path = str(ckpts[-1])
                log(f"  Auto-detected checkpoint: {resume_path}")
    if resume_path and resume_path != "auto" and Path(resume_path).exists():
        log(f"  Resuming from: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = ckpt.get("step", 0)
        log(f"  Resumed at step {start_step} (remaining: {args.max_steps - start_step})")

    # --- Data loaders ---
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"

    train_dataset = TokenDataset(train_path, seq_len=args.seq_len, dtype=dtype)
    sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=local_rank, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(
        train_dataset, batch_size=args.micro_batch,
        shuffle=(sampler is None), sampler=sampler,
        collate_fn=TokenCollator(), num_workers=4,
        pin_memory=True, drop_last=True,
    )

    eval_loader = None
    if val_path.exists():
        val_dataset = TokenDataset(val_path, seq_len=args.seq_len, dtype=dtype)
        eval_loader = DataLoader(
            val_dataset, batch_size=args.micro_batch, shuffle=False,
            collate_fn=TokenCollator(), num_workers=2,
            pin_memory=True, drop_last=True,
        )

    # --- Training loop ---
    model.train()
    data_iter = iter(train_loader)
    losses = []
    eval_history = {}
    start_time = time.time()

    for step in range(start_step, args.max_steps):
        optimizer.zero_grad()
        step_loss = 0.0

        for accum_step in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                if sampler is not None:
                    sampler.set_epoch(step)
                data_iter = iter(train_loader)
                batch = next(data_iter)

            input_ids = batch["input_ids"].to(device)
            targets = batch["targets"].to(device)

            result = model(input_ids, targets=targets)
            loss = result["loss"] / args.grad_accum
            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()

        losses.append(step_loss)

        if math.isnan(step_loss) or math.isinf(step_loss) or step_loss > 100:
            log(f"  DIVERGED at step {step}: loss={step_loss}")
            break

        if step % args.log_interval == 0:
            elapsed = time.time() - start_time
            tokens_seen = (step + 1) * args.micro_batch * world_size * args.grad_accum * args.seq_len
            tok_per_sec = tokens_seen / elapsed if elapsed > 0 else 0
            lr_now = optimizer.param_groups[0]["lr"]
            log(f"  step {step:>6d}  loss={step_loss:.4f}  lr={lr_now:.2e}  "
                f"tok/s={tok_per_sec:,.0f}  tokens={tokens_seen/1e9:.2f}B")

        if (step + 1) % args.eval_interval == 0 and eval_loader is not None:
            eval_loss = evaluate(model, eval_loader, device)
            eval_history[step + 1] = eval_loss
            log(f"  step {step + 1:>6d}  eval_loss={eval_loss:.4f}")

        if (step + 1) % args.save_interval == 0 and is_main_process():
            ckpt_dir = Path(args.output_dir) / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / f"step_{step+1}.pt"
            torch.save({
                "step": step + 1,
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "loss": step_loss,
                "config": {
                    "arch": args.arch, "width": args.width, "depth": args.depth,
                    "scheme": args.scheme, "lr": args.lr, "seq_len": args.seq_len,
                    "n_params": n_params, "vocab_size": vocab_size,
                },
            }, str(ckpt_path))
            log(f"  Saved checkpoint: {ckpt_path}")

            # Bound disk on long runs: keep only the most recent checkpoints.
            # The loss trajectory lives in training_log.json and --resume-from
            # auto only needs the latest; final.pt (saved at the end) is not
            # matched by step_*.pt. Without this, a 190k-step run at
            # save_interval=2000 would accumulate ~95 x ~13GB ~= 1.2TB.
            keep_last = getattr(args, "keep_last_checkpoints", 2)
            if keep_last and keep_last > 0:
                existing = sorted(ckpt_dir.glob("step_*.pt"),
                                  key=lambda p: int(p.stem.split("_")[1]))
                for old in existing[:-keep_last]:
                    try:
                        old.unlink()
                    except OSError:
                        pass

            # Save periodic training log (survives job timeout)
            elapsed_so_far = time.time() - start_time
            tokens_so_far = (step + 1) * args.micro_batch * world_size * args.grad_accum * args.seq_len
            periodic_log = {
                "config": {
                    "arch": args.arch, "width": args.width, "depth": args.depth,
                    "scheme": args.scheme, "lr": args.lr, "seed": args.seed,
                    "seq_len": args.seq_len, "micro_batch": args.micro_batch,
                    "grad_accum": args.grad_accum, "world_size": world_size,
                    "effective_batch": args.micro_batch * world_size * args.grad_accum,
                    "tokens_per_step": args.micro_batch * world_size * args.grad_accum * args.seq_len,
                    "max_steps": args.max_steps, "warmup_steps": args.warmup_steps,
                    "n_params": n_params, "vocab_size": vocab_size,
                    "data_dir": str(args.data_dir),
                },
                "current_step": step + 1,
                "current_loss": step_loss,
                "total_tokens": tokens_so_far,
                "wall_time_hours": elapsed_so_far / 3600,
                "throughput_tok_per_sec": tokens_so_far / elapsed_so_far if elapsed_so_far > 0 else 0,
                "eval_history": {str(k): v for k, v in eval_history.items()},
                "status": "running",
            }
            log_path = Path(args.output_dir) / "training_log.json"
            with open(log_path, "w") as f:
                json.dump(periodic_log, f, indent=2)

    # --- Final eval + save ---
    final_loss = losses[-1] if losses else float("nan")
    final_eval = None
    if eval_loader is not None and is_main_process():
        final_eval = evaluate(model, eval_loader, device)
        log(f"\n  Final eval loss: {final_eval:.4f}")

    elapsed = time.time() - start_time
    tokens_total = len(losses) * args.micro_batch * world_size * args.grad_accum * args.seq_len

    log(f"\n  Final train loss: {final_loss:.4f}")
    log(f"  Total tokens: {tokens_total/1e9:.2f}B")
    log(f"  Wall time: {elapsed/3600:.1f}h")
    log(f"  Throughput: {tokens_total/elapsed:,.0f} tok/s")

    if is_main_process():
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save final checkpoint
        torch.save({
            "step": len(losses),
            "model_state_dict": raw_model.state_dict(),
            "config": {
                "arch": args.arch, "width": args.width, "depth": args.depth,
                "scheme": args.scheme, "lr": args.lr, "seq_len": args.seq_len,
                "n_params": n_params, "vocab_size": vocab_size,
            },
        }, str(output_dir / "final.pt"))

        # Save training log
        log_data = {
            "config": {
                "arch": args.arch, "width": args.width, "depth": args.depth,
                "scheme": args.scheme, "lr": args.lr, "seed": args.seed,
                "seq_len": args.seq_len, "micro_batch": args.micro_batch,
                "grad_accum": args.grad_accum, "world_size": world_size,
                "effective_batch": args.micro_batch * world_size * args.grad_accum,
                "tokens_per_step": args.micro_batch * world_size * args.grad_accum * args.seq_len,
                "max_steps": args.max_steps, "warmup_steps": args.warmup_steps,
                "n_params": n_params, "vocab_size": vocab_size,
                "data_dir": str(args.data_dir),
            },
            "final_loss": final_loss,
            "final_eval_loss": final_eval,
            "total_tokens": tokens_total,
            "wall_time_hours": elapsed / 3600,
            "throughput_tok_per_sec": tokens_total / elapsed,
            "eval_history": {str(k): v for k, v in eval_history.items()},
            "actual_steps": len(losses),
        }
        with open(output_dir / "training_log.json", "w") as f:
            json.dump(log_data, f, indent=2)
        log(f"  Saved: {output_dir}/training_log.json")

    if world_size > 1:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="FineWeb Stage 2: Full-scale training")
    parser.add_argument("--arch", type=str, default="MHMH")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--scheme", type=str, default="mup_naive")
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data/fineweb-edu-20B")
    parser.add_argument("--output-dir", type=str, default="results/fineweb_stage2/mhmh_mup")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--save-interval", type=int, default=2000)
    parser.add_argument("--keep-last-checkpoints", type=int, default=2,
                        help="Keep only the most recent N step_*.pt (0=keep all). "
                             "Bounds disk on long runs; final.pt is always kept.")
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Checkpoint path to resume from, or 'auto' to find latest")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
