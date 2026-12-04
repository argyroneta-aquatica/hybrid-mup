"""Main training loop."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import DataLoader

from model.config import ModelConfig, TrainConfig
from model.hybrid_lm import HybridLM
from training.amp import AMPContext
from training.optimizer import build_optimizer
from training.scheduler import CosineWarmupScheduler
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.logging import Logger
from utils.metrics import perplexity, token_accuracy


class Trainer:
    """Main training loop with gradient accumulation, AMP, and logging."""

    def __init__(
        self,
        model: HybridLM,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        model_config: ModelConfig,
        train_config: TrainConfig,
        device: torch.device,
        eval_callback: Callable[[int, dict], None] | None = None,
        resume_from: str | None = None,
    ):
        self.model = model.to(device)
        if train_config.gradient_checkpointing:
            self.model.gradient_checkpointing = True
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model_config = model_config
        self.train_config = train_config
        self.device = device
        self.eval_callback = eval_callback

        self.optimizer = build_optimizer(model, train_config)
        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            warmup_steps=train_config.warmup_steps,
            max_steps=train_config.max_steps,
            min_lr=train_config.min_lr,
        )
        self.amp_ctx = AMPContext(dtype_str=train_config.dtype)

        # Gradient accumulation
        micro_bs = train_config.micro_batch_size or train_config.batch_size
        self.grad_accum_steps = max(1, train_config.batch_size // micro_bs)

        self.logger = Logger(
            project_name=train_config.project_name,
            run_name=f"{model_config.layer_pattern}_{model_config.d_model}d_{model_config.n_layers}L",
            use_wandb=train_config.use_wandb,
            use_tensorboard=train_config.use_tensorboard,
            config={**model_config.to_dict(), **train_config.to_dict()},
            tags=[f"d{model_config.d_model}", f"{model_config.n_layers}L", model_config.layer_pattern[:8]],
        )
        if train_config.use_wandb:
            self.logger.watch_model(self.model, log_freq=train_config.log_interval * 10)

        self.global_step = 0
        self.best_val_loss = float("inf")

        if resume_from:
            state = load_checkpoint(
                resume_from, self.model, self.optimizer, self.scheduler,
                device=device,
            )
            self.global_step = state.get("step", 0)
            self.best_val_loss = state.get("best_val_loss", float("inf"))
            print(f"Resumed from {resume_from} at step {self.global_step}")

    def train(self) -> None:
        """Run the main training loop."""
        self.model.train()
        train_iter = iter(self.train_loader)
        running_loss = 0.0
        tokens_processed = 0
        t_start = time.time()

        while self.global_step < self.train_config.max_steps:
            self.optimizer.zero_grad()
            accum_loss = 0.0

            for _micro_step in range(self.grad_accum_steps):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(self.train_loader)
                    batch = next(train_iter)

                input_ids = batch["input_ids"].to(self.device)
                targets = batch["targets"].to(self.device)

                with self.amp_ctx.autocast():
                    result = self.model(input_ids, targets=targets)
                    loss = result["loss"] / self.grad_accum_steps

                self.amp_ctx.scale_loss(loss).backward()
                accum_loss += loss.item()

            self.amp_ctx.step(self.optimizer, grad_clip=self.train_config.grad_clip)
            self.scheduler.step()
            self.global_step += 1

            running_loss += accum_loss
            tokens_processed += (
                self.train_config.batch_size * self.train_config.seq_len
            )

            # Logging
            if self.global_step % self.train_config.log_interval == 0:
                avg_loss = running_loss / self.train_config.log_interval
                elapsed = time.time() - t_start
                tok_per_sec = tokens_processed / elapsed if elapsed > 0 else 0

                lr = self.optimizer.param_groups[0]["lr"]
                metrics = {
                    "train/loss": avg_loss,
                    "train/perplexity": perplexity(avg_loss),
                    "train/lr": lr,
                    "train/tokens_per_sec": tok_per_sec,
                }
                self.logger.log(metrics, self.global_step)

                print(
                    f"Step {self.global_step:>6d} | "
                    f"loss {avg_loss:.4f} | "
                    f"ppl {perplexity(avg_loss):.1f} | "
                    f"lr {lr:.2e} | "
                    f"tok/s {tok_per_sec:.0f}"
                )

                running_loss = 0.0
                tokens_processed = 0
                t_start = time.time()

            # Evaluation
            if (
                self.val_loader is not None
                and self.global_step % self.train_config.eval_interval == 0
            ):
                val_loss = self.evaluate()
                self.model.train()

                if self.eval_callback is not None:
                    self.eval_callback(self.global_step, {
                        "val_loss": val_loss,
                        "val_perplexity": perplexity(val_loss),
                    })

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    save_checkpoint(
                        f"{self.train_config.checkpoint_dir}/best.pt",
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        step=self.global_step,
                        best_val_loss=self.best_val_loss,
                    )

            # Periodic save
            if self.global_step % self.train_config.save_interval == 0:
                save_checkpoint(
                    f"{self.train_config.checkpoint_dir}/step_{self.global_step}.pt",
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    step=self.global_step,
                    best_val_loss=self.best_val_loss,
                )
                self._rotate_checkpoints()

        # Final save
        save_checkpoint(
            f"{self.train_config.checkpoint_dir}/final.pt",
            self.model,
            self.optimizer,
            self.scheduler,
            step=self.global_step,
            best_val_loss=self.best_val_loss,
        )

        self.logger.log_summary({
            "best_val_loss": self.best_val_loss,
            "final_step": self.global_step,
            "total_params": sum(p.numel() for p in self.model.parameters()),
        })
        self.logger.close()

    def _rotate_checkpoints(self) -> None:
        """Delete old periodic checkpoints, keeping the most recent N."""
        keep = self.train_config.keep_last_n_checkpoints
        if keep <= 0:
            return
        ckpt_dir = Path(self.train_config.checkpoint_dir)
        step_files = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: p.stat().st_mtime)
        for old in step_files[:-keep]:
            old.unlink()

    @torch.no_grad()
    def evaluate(self) -> float:
        """Run evaluation and return average loss."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in self.val_loader:
            if n_batches >= self.train_config.eval_steps:
                break

            input_ids = batch["input_ids"].to(self.device)
            targets = batch["targets"].to(self.device)

            with self.amp_ctx.autocast():
                result = self.model(input_ids, targets=targets)
            total_loss += result["loss"].item()
            n_batches += 1

        avg_loss = total_loss / max(1, n_batches)
        ppl = perplexity(avg_loss)

        metrics = {"val/loss": avg_loss, "val/perplexity": ppl}
        self.logger.log(metrics, self.global_step)
        print(f"  [Eval] Step {self.global_step} | val_loss {avg_loss:.4f} | val_ppl {ppl:.1f}")

        return avg_loss
