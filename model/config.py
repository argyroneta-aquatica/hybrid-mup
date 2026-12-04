"""Model configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field, InitVar
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    # ---- Model dimensions ----
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int | None = None  # None => same as n_heads (MHA)
    d_ffn: int | None = None  # None => 8/3 * d_model (SwiGLU default)
    vocab_size: int = 100257
    max_seq_len: int = 2048
    tie_embeddings: bool = True

    # ---- Layer pattern ----
    # T=Transformer, M=Mamba, S=S4D, H=Hybrid, F=FFN, A=Attention-only, N=Mamba-2
    layer_pattern: str = "TTTTTTTTTTTT"

    # ---- FFN type ----
    ffn_type: str = "swiglu"  # "swiglu" | "relu2" (squared ReLU, used by Nemotron-H)

    # ---- Hybrid block settings ----
    hybrid_mode: str = "parallel"  # "parallel" | "sequential"
    hybrid_merge: str = "add"  # "add" | "gate" | "concat"
    hybrid_ssm_type: str = "M"  # "M" (Mamba) or "S" (S4D) inside hybrid blocks

    # ---- SSM parameters ----
    ssm_d_state: int = 16
    ssm_d_conv: int = 4
    ssm_expand: int = 2
    ssm_ngroups: int = 1  # Mamba-2 B/C groups; 8 for faithful Nemotron-H (default 1 = original repro)
    # GLA (Gated Linear Attention, block 'G') key/value expansion; fla defaults.
    gla_expand_k: float = 0.5
    gla_expand_v: float = 1.0
    ssm_expand_pattern: list[int] | None = None  # Per-layer expand override (len must match layer_pattern)
    ssm_dt_rank: str | int = "auto"  # "auto" => d_model // 16
    ssm_split_projections: bool = False  # split x_proj into dt/B/C for per-component LR
    use_cuda_kernels: bool = True  # Use mamba-ssm CUDA kernels if available
    ssm_true_zoh: bool = False  # True-ZOH discretization dB=(expm1(dt*A)/A)*B instead of the
    # simplified/Euler dB=dt*B. Forces the pure-PyTorch scan (fused kernels only implement the
    # simplified form). Diagnostic only for the Q4.1 true-ZOH control comparison.

    # ---- Depth scaling (Depth-μP) ----
    depth_scaling: bool = False  # Scale residual contributions by 1/sqrt(n_layers)

    # ---- Regularization ----
    dropout: float = 0.0
    attn_dropout: float = 0.0

    # ---- Training ----
    init_std: float = 0.02

    # ---- RoPE ----
    rope_theta: float = 10000.0
    use_rope: bool = True  # False for Nemotron-H style (no positional encoding in attention)

    def __post_init__(self) -> None:
        valid_chars = set("TMSHFANG")
        if not self.layer_pattern:
            raise ValueError("layer_pattern must not be empty")
        invalid = set(self.layer_pattern) - valid_chars
        if invalid:
            raise ValueError(
                f"Invalid layer_pattern characters: {invalid}. "
                f"Allowed: T (Transformer), M (Mamba), S (S4D), H (Hybrid), "
                f"F (FFN), A (Attention-only), N (Mamba-2), G (Gated Linear Attention)"
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        effective_kv = self.n_kv_heads if self.n_kv_heads is not None else self.n_heads
        if self.n_heads % effective_kv != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({effective_kv})"
            )
        valid_modes = ("parallel", "sequential")
        if self.hybrid_mode not in valid_modes:
            raise ValueError(
                f"hybrid_mode must be one of {valid_modes}, got '{self.hybrid_mode}'"
            )
        valid_merges = ("add", "gate", "concat")
        if self.hybrid_merge not in valid_merges:
            raise ValueError(
                f"hybrid_merge must be one of {valid_merges}, got '{self.hybrid_merge}'"
            )
        if self.ssm_expand_pattern is not None:
            if len(self.ssm_expand_pattern) != len(self.layer_pattern):
                raise ValueError(
                    f"ssm_expand_pattern length ({len(self.ssm_expand_pattern)}) must match "
                    f"layer_pattern length ({len(self.layer_pattern)})"
                )
            if any(e < 1 for e in self.ssm_expand_pattern):
                raise ValueError("ssm_expand_pattern values must be >= 1")

    @property
    def n_layers(self) -> int:
        return len(self.layer_pattern)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def effective_n_kv_heads(self) -> int:
        return self.n_kv_heads if self.n_kv_heads is not None else self.n_heads

    @property
    def effective_d_ffn(self) -> int:
        if self.d_ffn is not None:
            return self.d_ffn
        # SwiGLU: 8/3 * d_model rounded to multiple of 256
        raw = int(8 / 3 * self.d_model)
        return ((raw + 255) // 256) * 256

    @property
    def effective_dt_rank(self) -> int:
        if self.ssm_dt_rank == "auto":
            return max(1, self.d_model // 16)
        return int(self.ssm_dt_rank)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        with open(path) as f:
            raw = yaml.safe_load(f)
        model_cfg = raw.get("model", raw)
        return cls(**{k: v for k, v in model_cfg.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class TrainConfig:
    # ---- Optimization ----
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.1
    ssm_lr_scale: float = 0.1  # SSM A params get lr * this
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    batch_size: int = 32
    micro_batch_size: int | None = None  # for gradient accumulation
    max_steps: int = 100000
    warmup_steps: int = 2000

    # ---- Data ----
    dataset_path: str = "data/raw"
    tokenizer_name: str = "tiktoken"  # "tiktoken" | "sentencepiece"
    tokenizer_path: str | None = None  # path for sentencepiece model
    seq_len: int = 2048

    # ---- Logging ----
    log_interval: int = 10
    eval_interval: int = 500
    eval_steps: int = 50
    save_interval: int = 1000
    keep_last_n_checkpoints: int = 3  # periodic step_*.pt to keep (0 = keep all)
    checkpoint_dir: str = "checkpoints"
    project_name: str = "hybrid-lm"
    use_wandb: bool = False
    use_tensorboard: bool = True

    # ---- Mixed precision ----
    dtype: str = "bfloat16"  # "float32" | "float16" | "bfloat16"

    # ---- Memory optimization ----
    gradient_checkpointing: bool = False

    # ---- Distributed ----
    distributed: bool = False
    backend: str = "nccl"

    # ---- Reproducibility ----
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        with open(path) as f:
            raw = yaml.safe_load(f)
        train_cfg = raw.get("training", raw)
        return cls(**{k: v for k, v in train_cfg.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}
