"""Nemotron-H training: width transfer validation + scale comparison.

Supports single-GPU and DDP (via torchrun), AMP (bf16), and checkpoint
save/resume for long training runs.

Usage:
    # Single-GPU (small scale, Exp 025)
    python scripts/nemotron/run.py \
        --depth 32 --width 256 --scheme mup_naive --lr 1.0 \
        --data-dir data/wikitext103

    # DDP on 2 GPUs (scale comparison, Exp 028)
    torchrun --nproc_per_node=2 scripts/nemotron/run.py \
        --depth 48 --width 2048 --scheme mup_naive --lr 3.0 \
        --data-dir data/fineweb-edu-20B --max-steps 38000 \
        --amp --save-interval 5000 --output-dir results/exp028_nemotron_scale

    # Resume from checkpoint
    torchrun --nproc_per_node=2 scripts/nemotron/run.py \
        --depth 48 --width 2048 --scheme mup_naive --lr 3.0 \
        --data-dir data/fineweb-edu-20B --max-steps 38000 \
        --amp --save-interval 5000 --output-dir results/exp028_nemotron_scale \
        --resume-from results/exp028_nemotron_scale/checkpoints/step_20000.pt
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
from torch.utils.data import DataLoader, DistributedSampler

from model.hybrid_lm import HybridLM
from data.collator import TokenCollator
from data.dataset import TokenDataset
from parameterization.config_builder import (
    build_nemotron_model_config,
    build_nemotron_faithful_config,
)
from parameterization.schemes import apply_parameterization, build_param_groups
from training.scheduler import CosineWarmupScheduler
from utils.seed import set_seed

SCHEMES = ("sp", "mup_naive", "mup_blockwise", "mup_blockwise_faithful")


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def is_main_process():
    return not is_distributed() or dist.get_rank() == 0


def log(msg):
    if is_main_process():
        print(msg, flush=True)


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


@torch.no_grad()
def evaluate(model, eval_loader, device, amp_enabled=False):
    raw_model = model.module if isinstance(model, DDP) else model
    raw_model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in eval_loader:
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=torch.bfloat16):
            result = raw_model(input_ids, targets=targets)
        total_loss += result["loss"].item()
        n_batches += 1
    raw_model.train()
    if is_distributed():
        total = torch.tensor([total_loss, n_batches], device=device)
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        return (total[0] / total[1]).item()
    return total_loss / n_batches if n_batches > 0 else float("nan")


def save_checkpoint(model, optimizer, scheduler, step, args, output_dir):
    if not is_main_process():
        return
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if isinstance(model, DDP) else model
    ckpt = {
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": step,
        "config": {
            "depth": args.depth,
            "width": args.width,
            "scheme": args.scheme,
            "lr": args.lr,
            "vocab_size": getattr(args, '_vocab_size', 50257),
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "arch": "NEMOTRON",
            "gqa_ratio": args.gqa_ratio,
        },
    }
    path = ckpt_dir / f"step_{step}.pt"
    torch.save(ckpt, str(path))
    log(f"  Saved checkpoint: {path}")


def load_checkpoint(path, model, optimizer, scheduler, device):
    log(f"  Resuming from: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    raw_model = model.module if isinstance(model, DDP) else model
    raw_model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    start_step = ckpt["step"]
    log(f"  Resumed at step {start_step}")
    return start_step


def run_train(args):
    # DDP setup
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    if not train_path.exists():
        log(f"ERROR: Training data not found at {train_path}")
        sys.exit(1)

    dtype, vocab_size = detect_data_format(data_dir)
    args._vocab_size = vocab_size

    log(f"Nemotron-H Training")
    log(f"  depth={args.depth}, width={args.width}")
    log(f"  scheme={args.scheme}, lr={args.lr}")
    log(f"  device={device}, world_size={world_size}, seed={args.seed}")
    log(f"  steps={args.max_steps}, data={args.data_dir}")
    log(f"  dtype={dtype}, vocab_size={vocab_size}")
    log(f"  amp={args.amp}, batch={args.batch_size}, seq_len={args.seq_len}")
    if args.grad_accum > 1:
        log(f"  grad_accum={args.grad_accum}, effective_batch={args.batch_size * world_size * args.grad_accum}")
        log(f"  --max-steps {args.max_steps} is MICRO-batches -> "
            f"{args.max_steps // args.grad_accum} optimizer steps, "
            f"{args.max_steps * args.batch_size * args.seq_len * world_size:,} tokens")

    split_proj = args.scheme in ("mup_blockwise", "mup_blockwise_faithful")
    _builder = build_nemotron_faithful_config if args.faithful else build_nemotron_model_config
    config = _builder(
        depth=args.depth, width=args.width, vocab_size=vocab_size,
        depth_scaling=False, ssm_split_projections=split_proj,
        gqa_ratio=args.gqa_ratio,
    )
    model = HybridLM(config).to(device)
    apply_parameterization(model, args.scheme, config)
    n_params = sum(p.numel() for p in model.parameters())

    model.train()
    log(f"  Parameters: {n_params:,}  Layers: {config.n_layers}")
    log(f"  Pattern: {config.layer_pattern}")

    # Wrap in DDP
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    param_groups = build_param_groups(
        model.module if isinstance(model, DDP) else model,
        args.scheme, args.lr, config
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    # `--max-steps` counts micro-batches -- the loop below is
    # `for step in range(start_step, args.max_steps)` and takes an optimizer step
    # every `grad_accum` of them. `scheduler.step()` is likewise called once per
    # *optimizer* step, so the schedule has to be built for that count. Built for
    # the micro-batch count instead, as it was until 2026-09-01, a run with
    # grad_accum=8 advanced the cosine only 1/8 of the way and the learning rate
    # never annealed: 1500 micro-batches is 187 optimizer steps, of which a
    # warmup of 100 is 53%.
    opt_steps = max(1, args.max_steps // args.grad_accum)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=args.warmup_steps,
        max_steps=opt_steps, min_lr=args.lr * 0.01,
    )
    if args.warmup_steps >= opt_steps:
        log(f"  WARNING: warmup_steps={args.warmup_steps} >= optimizer steps "
            f"({opt_steps}); the learning rate never leaves warmup")

    # AMP scaler
    amp_enabled = args.amp and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled and args.amp_dtype == "float16")

    # Resume
    start_step = 0
    if args.resume_from:
        start_step = load_checkpoint(args.resume_from, model, optimizer, scheduler, device)

    # Data
    train_dataset = TokenDataset(train_path, seq_len=args.seq_len, dtype=dtype)
    sampler = DistributedSampler(train_dataset, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=(sampler is None), sampler=sampler,
        collate_fn=TokenCollator(), num_workers=2,
        pin_memory=torch.cuda.is_available(), drop_last=True,
    )

    eval_loader = None
    if val_path.exists():
        val_dataset = TokenDataset(val_path, seq_len=args.seq_len, dtype=dtype)
        eval_sampler = DistributedSampler(val_dataset, shuffle=False) if world_size > 1 else None
        eval_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            sampler=eval_sampler,
            collate_fn=TokenCollator(), num_workers=2,
            pin_memory=torch.cuda.is_available(), drop_last=True,
        )

    # Training loop
    losses = []
    eval_checkpoints = {}
    data_iter = iter(train_loader)
    random_baseline = math.log(vocab_size)
    output_dir = Path(args.output_dir)
    t_start = time.time()

    optimizer.zero_grad()

    for step in range(start_step, args.max_steps):
        if sampler is not None:
            sampler.set_epoch(step)

        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)

        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=torch.bfloat16):
            result = model(input_ids, targets=targets)
            loss = result["loss"] / args.grad_accum

        if amp_enabled and args.amp_dtype == "float16":
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % args.grad_accum == 0:
            if amp_enabled and args.amp_dtype == "float16":
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        loss_val = loss.item() * args.grad_accum
        losses.append(loss_val)

        if math.isnan(loss_val) or math.isinf(loss_val) or loss_val > 100:
            log(f"  Diverged at step {step}: loss={loss_val}")
            break

        if step % 100 == 0:
            elapsed = time.time() - t_start
            tok_per_sec = (step - start_step + 1) * args.batch_size * args.seq_len * world_size / elapsed if elapsed > 0 else 0
            log(f"  step {step:6d}  loss={loss_val:.4f}  tok/s={tok_per_sec:.0f}")

        # Eval
        if (step + 1) % args.eval_interval == 0 or step + 1 == args.max_steps:
            if eval_loader is not None:
                eval_loss = evaluate(model, eval_loader, device, amp_enabled)
                eval_checkpoints[step + 1] = eval_loss
                log(f"  step {step + 1:6d}  eval_loss={eval_loss:.4f}")

        # Save checkpoint
        if args.save_interval > 0 and (step + 1) % args.save_interval == 0:
            save_checkpoint(model, optimizer, scheduler, step + 1, args, output_dir)

    # Final eval + save
    final_loss = losses[-1] if losses else float("nan")
    diverged = math.isnan(final_loss) or math.isinf(final_loss) or final_loss > 100

    final_eval_loss = None
    if eval_loader is not None and not diverged:
        final_eval_loss = evaluate(model, eval_loader, device, amp_enabled)
        log(f"\n  Final eval loss: {final_eval_loss:.4f}")

    elapsed = time.time() - t_start
    # `len(losses)` is appended once per micro-batch, and a micro-batch is
    # batch_size x seq_len tokens per rank. Multiplying by grad_accum as well
    # counted every token grad_accum times: at grad_accum=8 this reported 8x the
    # tokens actually seen, and therefore 8x the throughput. The inflated figure
    # was 397 TFLOPS for a 411M model on an A6000 whose bf16 dense peak is ~77.5,
    # i.e. physically impossible.
    total_tokens = len(losses) * args.batch_size * args.seq_len * world_size
    log(f"\n  Final train loss: {final_loss:.4f}")
    log(f"  Diverged:         {diverged}")
    log(f"  Wall time:        {elapsed / 3600:.2f} hours")
    log(f"  Throughput:       {total_tokens / elapsed:.0f} tok/s")

    # Save final checkpoint. Use the ABSOLUTE step (start_step + steps run
    # this invocation) so resumed runs name the final checkpoint correctly
    # (len(losses) alone counts only this invocation's steps).
    if args.save_interval > 0:
        save_checkpoint(model, optimizer, scheduler, start_step + len(losses), args, output_dir)

    # Save results JSON
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
        # The seed is in the name when it is not the default: without it, repeats
        # of one cell with different seeds overwrite each other's file, and a
        # reader sees one loss where several runs happened. The default seed stays
        # bare, so the names match the paper's result files.
        seed_tag = "" if args.seed == 42 else f"_s{args.seed}"
        fname = f"NEMO_d{args.depth}_w{args.width}_{args.scheme}_lr{args.lr}{seed_tag}.json"
        out_path = output_dir / fname

        results = {
            "config": {
                "phase": "nemotron_scale",
                "arch": "NEMOTRON",
                "depth": args.depth,
                "width": args.width,
                "scheme": args.scheme,
                "lr": args.lr,
                "gqa_ratio": args.gqa_ratio,
                "seed": args.seed,
                "vocab_size": vocab_size,
                "seq_len": args.seq_len,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "world_size": world_size,
                "effective_batch": args.batch_size * world_size * args.grad_accum,
                "max_steps": args.max_steps,
                "warmup_steps": args.warmup_steps,
                "eval_interval": args.eval_interval,
                "n_params": n_params,
                "n_layers": config.n_layers,
                "d_model": config.d_model,
                "n_heads": config.n_heads,
                "d_ffn": config.d_ffn,
                "layer_pattern": config.layer_pattern,
                "ffn_type": config.ffn_type,
                "use_rope": config.use_rope,
                "amp": args.amp,
            },
            "losses": losses,
            "eval_checkpoints": {str(k): v for k, v in eval_checkpoints.items()},
            "final_loss": final_loss,
            "final_eval_loss": final_eval_loss,
            "random_baseline": random_baseline,
            "relative_improvement": (random_baseline - final_loss) / random_baseline if not diverged else 0.0,
            "diverged": diverged,
            "actual_steps": len(losses),
            "wall_time_hours": elapsed / 3600,
            "throughput_tok_per_sec": total_tokens / elapsed if elapsed > 0 else 0,
        }

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        log(f"  Results saved to: {out_path}")

    if world_size > 1:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Nemotron-H training")
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--scheme", type=str, required=True, choices=SCHEMES)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data/wikitext103")
    parser.add_argument("--output-dir", type=str, default="results/exp025_nemotron_v2_fixedsched")
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--faithful", action="store_true",
                        help="use build_nemotron_faithful_config (official 8B structure: "
                             "MLP 5.25x, SSM state 128, Mamba ngroups 8, attn head_dim 128; "
                             "widths must be >=512 for GQA-4)")
    parser.add_argument("--amp", action="store_true", help="Enable AMP (bf16)")
    parser.add_argument("--amp-dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--save-interval", type=int, default=0, help="Checkpoint every N steps (0=disabled)")
    parser.add_argument("--resume-from", type=str, default=None, help="Resume from checkpoint path")
    parser.add_argument("--gqa-ratio", type=int, default=1,
                        help="Query-to-KV head grouping. 1 = MHA (legacy default), "
                             "4 = Nemotron-H 8B GQA (n_kv_heads = n_heads/4).")

    args = parser.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
