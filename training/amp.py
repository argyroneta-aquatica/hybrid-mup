"""Mixed-precision training helpers."""

from __future__ import annotations

from contextlib import contextmanager

import torch


def get_dtype(dtype_str: str) -> torch.dtype:
    """Convert string dtype to torch dtype."""
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype_str not in mapping:
        raise ValueError(f"Unknown dtype: {dtype_str}. Choose from {list(mapping.keys())}")
    return mapping[dtype_str]


class AMPContext:
    """Mixed-precision context manager and gradient scaler."""

    def __init__(self, dtype_str: str = "bfloat16", enabled: bool = True):
        self.dtype = get_dtype(dtype_str)
        self.enabled = enabled and dtype_str != "float32"
        self.device_type = "cuda" if torch.cuda.is_available() else "cpu"

        # GradScaler only needed for float16 (bfloat16 doesn't need it)
        self.use_scaler = self.enabled and self.dtype == torch.float16
        self.scaler = torch.amp.GradScaler(enabled=self.use_scaler)

    @contextmanager
    def autocast(self):
        """Context manager for automatic mixed precision."""
        if self.enabled and self.device_type == "cuda":
            with torch.amp.autocast(device_type=self.device_type, dtype=self.dtype):
                yield
        else:
            yield

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        if self.use_scaler:
            return self.scaler.scale(loss)
        return loss

    def step(self, optimizer: torch.optim.Optimizer, grad_clip: float | None = None) -> None:
        if self.use_scaler:
            if grad_clip is not None:
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for group in optimizer.param_groups for p in group["params"]],
                    grad_clip,
                )
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    [p for group in optimizer.param_groups for p in group["params"]],
                    grad_clip,
                )
            optimizer.step()
