"""Logging utilities for Wandb and TensorBoard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch.nn as nn


class Logger:
    """Unified logger supporting Wandb and TensorBoard."""

    def __init__(
        self,
        project_name: str = "hybrid-lm",
        run_name: str | None = None,
        use_wandb: bool = False,
        use_tensorboard: bool = True,
        log_dir: str = "runs",
        config: dict | None = None,
        tags: list[str] | None = None,
    ):
        self._wandb_run = None
        self._tb_writer = None

        if use_wandb:
            import wandb
            self._wandb_run = wandb.init(
                project=project_name,
                name=run_name,
                config=config,
                tags=tags,
                save_code=False,
            )

        if use_tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self._tb_writer = SummaryWriter(log_dir=str(Path(log_dir) / project_name))

    def watch_model(self, model: nn.Module, log_freq: int = 100) -> None:
        """Enable wandb gradient and parameter histograms."""
        if self._wandb_run is not None:
            import wandb
            wandb.watch(model, log="all", log_freq=log_freq)

    def log(self, metrics: dict[str, Any], step: int) -> None:
        """Log metrics at a given step."""
        if self._wandb_run is not None:
            import wandb
            wandb.log(metrics, step=step)

        if self._tb_writer is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self._tb_writer.add_scalar(key, value, step)

    def log_summary(self, summary: dict[str, Any]) -> None:
        """Log summary metrics (final results, best values)."""
        if self._wandb_run is not None:
            import wandb
            for k, v in summary.items():
                wandb.run.summary[k] = v

    def log_artifact(self, path: str, name: str, artifact_type: str = "model") -> None:
        """Log a file as a wandb artifact."""
        if self._wandb_run is not None:
            import wandb
            artifact = wandb.Artifact(name, type=artifact_type)
            artifact.add_file(path)
            wandb.log_artifact(artifact)

    def close(self) -> None:
        """Cleanup logging resources."""
        if self._wandb_run is not None:
            import wandb
            wandb.finish()
        if self._tb_writer is not None:
            self._tb_writer.close()
