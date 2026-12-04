"""Shared helpers for per-component gradient / update measurement scripts.

Used by ``scripts/measure.py`` and the deprecated wrappers
``scripts/measure_gradients.py`` / ``measure_gradients_joint.py`` /
``measure_updates_joint.py`` (which now redirect into the unified entry
point).

This module factors out:
- ``detect_data_format`` — auto-detect tokenizer dtype + vocab size
- ``classify_param`` — group a parameter name into a component bucket
- ``aggregate_components`` — weighted-RMS reduction across a list of tensors
- ``rms_sq`` — element-wise mean square (the building block for RMS aggregation)

The classification covers Transformer (Q/K/V/O, FFN), Mamba (in/out/conv/
x_proj/dt_proj/B/C/A_log/D), embedding/lm_head, and norm parameters.
Variants such as ``.wq.`` / ``w_gate`` are recognised so the same classifier
works on alternative naming conventions.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch


def detect_data_format(data_dir: Path) -> tuple[str, int]:
    """Return ``(dtype_str, vocab_size)`` for a tokenized data directory.

    Prefers ``meta.json`` / ``train.meta.json`` when present; otherwise
    inspects ``train.bin`` to infer the tokenizer width.
    """
    for meta_name in ("meta.json", "train.meta.json"):
        meta_path = data_dir / meta_name
        if meta_path.exists():
            meta = json.load(open(meta_path))
            return meta.get("dtype", "uint16"), meta.get("vocab_size", 50257)
    train_path = data_dir / "train.bin"
    sample = np.fromfile(str(train_path), dtype=np.uint32, count=100000)
    if int(sample.max()) >= 65536:
        full = np.fromfile(str(train_path), dtype=np.uint32)
        max_id = int(full.max())
        return "uint32", 100277 if max_id < 100277 else max_id + 1
    return "uint16", 50257


_ATTN_PROJ_PATTERNS = ("q_proj", "k_proj", "v_proj", "o_proj",
                       ".wq.", ".wk.", ".wv.", ".wo.")
_FFN_PATTERNS = ("gate_proj", "up_proj", "down_proj",
                 "w_gate", "w_up", "w_down")


def classify_param(name: str) -> str:
    """Map a parameter name to its component bucket.

    Buckets:
        embedding, lm_head, attn_proj, attn_other, ffn,
        gla_gk_proj, gla_g_proj,
        mamba_in_proj, mamba_out_proj, mamba_conv, mamba_dt_proj,
        mamba_B, mamba_C, mamba_A_log, mamba_D, mamba_ssm,
        norm, other
    """
    if "token_embed" in name:
        return "embedding"
    if "lm_head" in name:
        return "lm_head"
    # GLA's recurrent machinery, checked BEFORE the attention patterns: "gk_proj"
    # contains "k_proj", so without this it lands in attn_proj and is averaged in
    # with q/k/v. That hid the question we are asking -- whether GLA carries the
    # per-component gradient-scale disparity the mechanism claims g/sqrt(v) absorbs.
    if "gk_proj" in name:
        return "gla_gk_proj"      # gated decay projection
    if "g_proj" in name:
        return "gla_g_proj"       # output gate
    if any(k in name for k in _ATTN_PROJ_PATTERNS):
        return "attn_proj"
    if any(k in name for k in _FFN_PATTERNS):
        return "ffn"
    if "attn" in name and "norm" not in name:
        return "attn_other"
    if "in_proj" in name:
        return "mamba_in_proj"
    if "out_proj" in name:
        return "mamba_out_proj"
    if "conv1d" in name:
        return "mamba_conv"
    if "x_proj" in name or "dt_proj" in name:
        return "mamba_dt_proj"
    if "B_proj" in name:
        return "mamba_B"
    if "C_proj" in name:
        return "mamba_C"
    if "A_log" in name:
        return "mamba_A_log"
    if "D" in name and "norm" not in name:
        return "mamba_D"
    if "norm" in name:
        return "norm"
    if "ssm" in name or "selective" in name:
        return "mamba_ssm"
    return "other"


def rms_sq(t: torch.Tensor) -> float:
    """Element-wise mean-square of ``t`` as a float (no batch dim assumed)."""
    return t.detach().float().pow(2).mean().item()


def aggregate_components(
    parts_by_component: Mapping[str, Iterable[Mapping]]
) -> dict[str, float]:
    """Weighted-RMS reduction across each component's parameter list.

    Each entry in ``parts_by_component[c]`` must have ``rms_sq`` and ``numel``
    keys. Returns ``{c: sqrt(weighted_mean_rms_sq)}``.
    """
    out: dict[str, float] = {}
    for comp, parts in parts_by_component.items():
        total_sq = 0.0
        total_n = 0
        for pt in parts:
            total_sq += pt["rms_sq"] * pt["numel"]
            total_n += pt["numel"]
        out[comp] = (total_sq / total_n) ** 0.5 if total_n else 0.0
    return out


__all__ = [
    "detect_data_format",
    "classify_param",
    "rms_sq",
    "aggregate_components",
]
