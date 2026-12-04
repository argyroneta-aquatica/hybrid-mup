"""Config builders for Phase 1, Phase 2a, and Phase 2b experiments."""

from __future__ import annotations

from model.config import ModelConfig

# Width sweep table from protocol §3.1
# (d_model, n_heads, d_ffn, ssm_d_state)
WIDTH_TABLE: dict[int, tuple[int, int, int, int]] = {
    128:  (128,  4,  352,  16),
    256:  (256,  8,  704,  16),
    512:  (512,  16, 1408, 16),
    1024: (1024, 32, 2816, 16),
    2048: (2048, 64, 5632, 16),
    4096: (4096, 128, 11264, 16),
}

VALID_ARCHS = ("MT", "TM", "TT", "MM")


def build_phase1_model_config(
    arch: str,
    width: int,
    vocab_size: int = 1024,
    ssm_split_projections: bool = False,
    max_seq_len: int = 256,
) -> ModelConfig:
    """Build a 2-block ModelConfig for Phase 1 experiments.

    Args:
        arch: Architecture string — one of MT, TM, TT, MM.
        width: Model width (d_model). Must be a key in WIDTH_TABLE.
        vocab_size: Vocabulary size (1024 for Phase 1a, 50257 for Phase 1b).
        ssm_split_projections: Whether to split x_proj into dt/B/C for
            independent LR scaling under block-wise μP.

    Returns:
        ModelConfig with 2 layers matching the specified architecture.
    """
    if arch not in VALID_ARCHS:
        raise ValueError(f"arch must be one of {VALID_ARCHS}, got '{arch}'")
    if width not in WIDTH_TABLE:
        raise ValueError(f"width must be one of {sorted(WIDTH_TABLE)}, got {width}")

    d_model, n_heads, d_ffn, ssm_d_state = WIDTH_TABLE[width]

    return ModelConfig(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_heads,  # MHA, not GQA — cleaner for width scaling study
        d_ffn=d_ffn,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        tie_embeddings=False,  # Required for μP (separate embed/lm_head init)
        layer_pattern=arch,
        ssm_d_state=ssm_d_state,
        ssm_d_conv=4,
        ssm_expand=2,
        ssm_split_projections=ssm_split_projections,
        dropout=0.0,
        attn_dropout=0.0,
    )


# ---------------------------------------------------------------------------
# Phase 2a: Depth accumulation for serial architectures
# ---------------------------------------------------------------------------

# Base repeating units for each architecture abbreviation
PHASE2A_ARCH_UNITS: dict[str, str] = {
    "MTMT": "MT",  # repeated depth/2 times
    "TMTM": "TM",
    "TT":   "T",   # repeated depth times
    "MM":   "M",
    # AI21 Jamba (1:7 Mamba:Transformer ratio, dense — no MoE).
    # Unit length 8 → depth 16 expands to "MMMMMMMTMMMMMMMT".
    "JAMBA": "MMMMMMMT",
}
PHASE2A_ARCHS = tuple(PHASE2A_ARCH_UNITS.keys())
PHASE2A_DEPTHS = (4, 8, 16, 32)


def build_phase2a_model_config(
    arch: str,
    depth: int,
    width: int = 512,
    vocab_size: int = 50257,
    depth_scaling: bool = False,
    ssm_split_projections: bool = False,
    max_seq_len: int = 256,
) -> ModelConfig:
    """Build a multi-block ModelConfig for Phase 2a depth experiments.

    Fixed width=512 by default (d_model=512, n_heads=16, d_ffn=1408).
    Pattern is repeated to reach target depth:
      MTMT at depth=8 -> "MTMTMTMT"
      TT at depth=16  -> "TTTTTTTTTTTTTTTT"

    Args:
        arch: Architecture abbreviation — one of MTMT, TMTM, TT, MM.
        depth: Target number of layers (must be divisible by unit length).
        width: Model width (d_model). Must be a key in WIDTH_TABLE.
        vocab_size: Vocabulary size (50257 for WikiText-2 training).
        depth_scaling: Whether to apply Depth-μP (1/sqrt(n_layers) residual scaling).
        ssm_split_projections: Whether to split x_proj for per-component LR scaling.

    Returns:
        ModelConfig with the specified depth and architecture pattern.
    """
    if arch not in PHASE2A_ARCH_UNITS:
        raise ValueError(f"arch must be one of {PHASE2A_ARCHS}, got '{arch}'")
    if width not in WIDTH_TABLE:
        raise ValueError(f"width must be one of {sorted(WIDTH_TABLE)}, got {width}")

    unit = PHASE2A_ARCH_UNITS[arch]
    if depth % len(unit) != 0:
        raise ValueError(
            f"depth ({depth}) must be divisible by unit length "
            f"({len(unit)} for arch '{arch}')"
        )

    layer_pattern = unit * (depth // len(unit))
    d_model, n_heads, d_ffn, ssm_d_state = WIDTH_TABLE[width]

    return ModelConfig(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_heads,  # MHA, not GQA
        d_ffn=d_ffn,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        tie_embeddings=False,
        layer_pattern=layer_pattern,
        depth_scaling=depth_scaling,
        ssm_d_state=ssm_d_state,
        ssm_d_conv=4,
        ssm_expand=2,
        ssm_split_projections=ssm_split_projections,
        dropout=0.0,
        attn_dropout=0.0,
    )


# ---------------------------------------------------------------------------
# Phase 2b: Depth accumulation for hybrid architectures
# ---------------------------------------------------------------------------

PHASE2B_ARCH_UNITS: dict[str, str] = {
    "HTHT": "HT",  # Hybrid -> Transformer alternating
    "THTH": "TH",  # Transformer -> Hybrid alternating
    "HHHH": "H",   # Pure Hybrid
    "MHMH": "MH",  # Mamba -> Hybrid alternating
    "HMHM": "HM",  # Hybrid -> Mamba alternating
}
PHASE2B_ARCHS = tuple(PHASE2B_ARCH_UNITS.keys())
PHASE2B_DEPTHS = (4, 8, 16, 32)


def build_phase2b_model_config(
    arch: str,
    depth: int,
    width: int = 512,
    vocab_size: int = 50257,
    depth_scaling: bool = False,
    hybrid_mode: str = "parallel",
    hybrid_merge: str = "add",
    ssm_split_projections: bool = False,
    max_seq_len: int = 256,
) -> ModelConfig:
    """Build a multi-block ModelConfig for Phase 2b depth experiments with H blocks.

    Same structure as Phase 2a but architectures include Hybrid (H) blocks.
    Pattern is repeated to reach target depth:
      HTHT at depth=8 -> "HTHTHTHT"
      HHHH at depth=16 -> "HHHHHHHHHHHHHHHH"
    """
    if arch not in PHASE2B_ARCH_UNITS:
        raise ValueError(f"arch must be one of {PHASE2B_ARCHS}, got '{arch}'")
    if width not in WIDTH_TABLE:
        raise ValueError(f"width must be one of {sorted(WIDTH_TABLE)}, got {width}")

    unit = PHASE2B_ARCH_UNITS[arch]
    if depth % len(unit) != 0:
        raise ValueError(
            f"depth ({depth}) must be divisible by unit length "
            f"({len(unit)} for arch '{arch}')"
        )

    layer_pattern = unit * (depth // len(unit))
    d_model, n_heads, d_ffn, ssm_d_state = WIDTH_TABLE[width]

    return ModelConfig(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_heads,
        d_ffn=d_ffn,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        tie_embeddings=False,
        layer_pattern=layer_pattern,
        depth_scaling=depth_scaling,
        hybrid_mode=hybrid_mode,
        hybrid_merge=hybrid_merge,
        ssm_d_state=ssm_d_state,
        ssm_d_conv=4,
        ssm_expand=2,
        ssm_split_projections=ssm_split_projections,
        dropout=0.0,
        attn_dropout=0.0,
    )


# ---------------------------------------------------------------------------
# Nemotron-H: Sparse attention with Mamba + FFN interleaving
# ---------------------------------------------------------------------------

def _build_nemotron_pattern(depth: int, attn_ratio: float = 0.08) -> str:
    """Build a Nemotron-H style layer pattern.

    Architecture (arXiv:2504.03624): Mamba-2 + MLP layers interleaved,
    with ~8% self-attention layers evenly dispersed.

    In our block system:
    - N = Mamba-2 layer (SSD, requires mamba_ssm)
    - F = FFN layer (MLP only)
    - A = Attention-only layer (replaces an N in an NF pair)

    The base pattern alternates N and F (like Nemotron-H's Mamba-2+MLP).
    A small fraction of N positions are replaced by A (attention-only).
    First layer is always N, last layer is always F.
    """
    # Number of NF pairs
    n_pairs = depth // 2
    # Number of attention positions (A replaces an N in an NF pair)
    n_attn = max(1, round(n_pairs * attn_ratio))

    # Evenly space attention positions among the pairs
    attn_positions = set()
    for i in range(n_attn):
        pos = round((i + 1) * n_pairs / (n_attn + 1))
        pos = min(pos, n_pairs - 1)  # don't put A at the very last pair
        if pos == 0:
            pos = 1  # don't put A at position 0 (first layer must be N)
        attn_positions.add(pos)

    pattern = []
    for pair_idx in range(n_pairs):
        if pair_idx in attn_positions:
            pattern.append("A")  # A = attention-only (replaces N)
            pattern.append("F")  # paired FFN layer
        else:
            pattern.append("N")
            pattern.append("F")

    return "".join(pattern[:depth])


NEMOTRON_DEPTHS = (16, 32, 48)


def build_nemotron_model_config(
    depth: int,
    width: int = 512,
    vocab_size: int = 50257,
    depth_scaling: bool = False,
    ssm_split_projections: bool = False,
    attn_ratio: float = 0.08,
    gqa_ratio: int = 1,
    max_seq_len: int = 256,
) -> ModelConfig:
    """Build a Nemotron-H style ModelConfig.

    Nemotron-H (NVIDIA, arXiv:2504.03624) uses ~8% attention layers
    with the rest being Mamba + MLP, interleaved. The published 8B
    model uses GQA with `n_heads / n_kv_heads = 4` and no positional
    encoding in attention.

    Args:
        depth: Total number of layers (must be even).
        width: Model width (d_model). Must be a key in WIDTH_TABLE.
        vocab_size: Vocabulary size.
        depth_scaling: Whether to apply Depth-μP.
        ssm_split_projections: Whether to split x_proj for block-wise μP.
        attn_ratio: Fraction of attention layers (default 0.08 = 8%).
        gqa_ratio: Query-to-KV head grouping. 1 = MHA (n_kv_heads = n_heads,
            our original repro), 4 = Nemotron-H 8B GQA (n_kv_heads = n_heads/4).
            Must divide n_heads evenly.
    """
    if depth % 2 != 0:
        raise ValueError(f"depth must be even for Nemotron-H, got {depth}")
    if width not in WIDTH_TABLE:
        raise ValueError(f"width must be one of {sorted(WIDTH_TABLE)}, got {width}")

    layer_pattern = _build_nemotron_pattern(depth, attn_ratio)
    d_model, n_heads, d_ffn, ssm_d_state = WIDTH_TABLE[width]

    if n_heads % gqa_ratio != 0:
        raise ValueError(
            f"gqa_ratio ({gqa_ratio}) must divide n_heads ({n_heads}) at width={width}"
        )
    n_kv_heads = n_heads // gqa_ratio

    return ModelConfig(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_ffn=d_ffn,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        tie_embeddings=False,
        layer_pattern=layer_pattern,
        depth_scaling=depth_scaling,
        ffn_type="relu2",   # Nemotron-H uses squared ReLU
        use_rope=False,      # Nemotron-H has no positional encoding in attention
        ssm_d_state=ssm_d_state,
        ssm_d_conv=4,
        ssm_expand=2,
        ssm_split_projections=ssm_split_projections,
        dropout=0.0,
        attn_dropout=0.0,
    )


# Official nvidia/Nemotron-H-8B-Base-8K structural constants, from its config.json
# (no weights).
NEMOTRON_FAITHFUL_HEAD_DIM = 128
NEMOTRON_FAITHFUL_MLP_RATIO = 5.25
NEMOTRON_FAITHFUL_SSM_STATE = 128
NEMOTRON_FAITHFUL_NGROUPS = 8
NEMOTRON_FAITHFUL_WIDTHS = (512, 1024, 2048)  # head_dim=128 + GQA-4 needs >=4 heads


def build_nemotron_faithful_config(
    depth: int,
    width: int = 512,
    vocab_size: int = 50257,
    depth_scaling: bool = False,
    ssm_split_projections: bool = False,
    attn_ratio: float = 0.08,
    gqa_ratio: int = 4,
    max_seq_len: int = 256,
) -> ModelConfig:
    """Nemotron-H config aligned to NVIDIA's official 8B structure.

    Fixes the four fidelity gaps the config diff found vs
    nvidia/Nemotron-H-8B-Base-8K: MLP intermediate 5.25x (not our 2.75x), SSM
    state 128 (not 16), Mamba n_groups 8 (not 1), attention head_dim 128 (not 32).
    All four are width-CONSTANT, so naive-muP width transfer is unaffected — this
    only makes the structure canonical. head_dim=128 forces n_heads = width/128,
    so with GQA-4 the smallest valid width is 512 (4 heads -> 1 KV head); the
    supported width ladder is NEMOTRON_FAITHFUL_WIDTHS = (512, 1024, 2048).
    The Mamba *head* dim stays 64 (Mamba2Block), matching the official mamba_head_dim.
    """
    if depth % 2 != 0:
        raise ValueError(f"depth must be even for Nemotron-H, got {depth}")
    if width % NEMOTRON_FAITHFUL_HEAD_DIM != 0:
        raise ValueError(
            f"width ({width}) must be divisible by head_dim {NEMOTRON_FAITHFUL_HEAD_DIM}")
    n_heads = width // NEMOTRON_FAITHFUL_HEAD_DIM
    if n_heads % gqa_ratio != 0:
        raise ValueError(
            f"faithful head_dim=128 gives {n_heads} attention head(s) at width={width}; "
            f"gqa_ratio ({gqa_ratio}) must divide it (use width>=512 for GQA-4)")
    n_kv_heads = n_heads // gqa_ratio
    d_ffn = round(width * NEMOTRON_FAITHFUL_MLP_RATIO)
    layer_pattern = _build_nemotron_pattern(depth, attn_ratio)

    return ModelConfig(
        d_model=width,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_ffn=d_ffn,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        tie_embeddings=False,
        layer_pattern=layer_pattern,
        depth_scaling=depth_scaling,
        ffn_type="relu2",
        use_rope=False,
        ssm_d_state=NEMOTRON_FAITHFUL_SSM_STATE,
        ssm_d_conv=4,
        ssm_expand=2,
        ssm_ngroups=NEMOTRON_FAITHFUL_NGROUPS,
        ssm_split_projections=ssm_split_projections,
        dropout=0.0,
        attn_dropout=0.0,
    )


# ---------------------------------------------------------------------------
# GLA-Transformer hybrid (block 'G' = Gated Linear Attention): does g/√v generalize
# to another real-valued linear-recurrent family? Analogous to MTMT but with GLA in
# place of Mamba.
# ---------------------------------------------------------------------------

def build_gla_hybrid_config(
    depth: int,
    width: int = 512,
    vocab_size: int = 50257,
    depth_scaling: bool = False,
    max_seq_len: int = 256,
) -> ModelConfig:
    """Build a GLA-Transformer hybrid (GTGT...) ModelConfig.

    G = Gated Linear Attention (needs flash-linear-attention), T = Transformer
    (GQA attention + SwiGLU FFN, with RoPE). First layer G, alternating with T,
    matching the MTMT serial-hybrid structure so the coord-check / LR sweep is
    apples-to-apples with the Mamba hybrids. GLA num_heads = n_heads scales with
    width, so its per-head dims are width-invariant (μP-consistent).
    """
    if depth % 2 != 0:
        raise ValueError(f"depth must be even for the GLA hybrid, got {depth}")
    if width not in WIDTH_TABLE:
        raise ValueError(f"width must be one of {sorted(WIDTH_TABLE)}, got {width}")

    d_model, n_heads, d_ffn, _ = WIDTH_TABLE[width]
    layer_pattern = ("GT" * (depth // 2))[:depth]

    return ModelConfig(
        d_model=d_model,
        n_heads=n_heads,
        d_ffn=d_ffn,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        tie_embeddings=False,
        layer_pattern=layer_pattern,
        depth_scaling=depth_scaling,
        ffn_type="swiglu",
        use_rope=True,
        dropout=0.0,
        attn_dropout=0.0,
    )
