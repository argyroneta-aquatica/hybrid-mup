"""AdamW optimizer with SSM-aware parameter groups."""

from __future__ import annotations

import torch
from model.config import ModelConfig, TrainConfig


def build_optimizer(
    model: torch.nn.Module,
    train_config: TrainConfig,
) -> torch.optim.AdamW:
    """Build AdamW with separate param groups for SSM A parameters.

    SSM A parameters (A_log, A_imag) get:
    - Reduced learning rate (ssm_lr_scale * lr)
    - No weight decay
    """
    ssm_a_params = []
    decay_params = []
    no_decay_params = []

    ssm_a_names = {"A_log", "A_imag"}
    no_decay_names = {"bias", "norm", "D"}  # substrings

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Check if this is an SSM A parameter
        param_basename = name.split(".")[-1]
        if param_basename in ssm_a_names:
            ssm_a_params.append(param)
        elif any(nd in name for nd in no_decay_names):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": train_config.weight_decay, "lr": train_config.lr},
        {"params": no_decay_params, "weight_decay": 0.0, "lr": train_config.lr},
        {
            "params": ssm_a_params,
            "weight_decay": 0.0,
            "lr": train_config.lr * train_config.ssm_lr_scale,
        },
    ]

    # Filter out empty groups
    param_groups = [g for g in param_groups if g["params"]]

    return torch.optim.AdamW(
        param_groups,
        betas=(train_config.beta1, train_config.beta2),
    )
