"""Distributed training helpers (DDP/FSDP)."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    if is_distributed():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    if is_distributed():
        return dist.get_world_size()
    return 1


def is_main_process() -> bool:
    return get_rank() == 0


def setup_distributed(backend: str = "nccl") -> None:
    """Initialize distributed process group from environment variables."""
    if not dist.is_available():
        return
    if "RANK" not in os.environ:
        return

    dist.init_process_group(backend=backend)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)


def cleanup_distributed() -> None:
    """Destroy distributed process group."""
    if is_distributed():
        dist.destroy_process_group()


def wrap_ddp(model: torch.nn.Module) -> torch.nn.Module:
    """Wrap model with DistributedDataParallel if distributed."""
    if not is_distributed():
        return model
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    return torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
    )
