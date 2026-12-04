"""Parameterization schemes: SP, naïve μP, block-wise μP+μP-SSM.

Two public functions:
- apply_parameterization(model, scheme, config) — re-init weights
- build_param_groups(model, scheme, base_lr, config) — optimizer param groups
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from model.blocks.attn_block import AttentionBlock
from model.blocks.ffn_block import FFNBlock
from model.blocks.mamba_block import MambaBlock
from model.blocks.transformer_block import TransformerBlock
from model.config import ModelConfig

try:
    from model.blocks.mamba2_block import Mamba2Block
except ImportError:
    Mamba2Block = None
from model.layers.selective_scan import SelectiveScan


VALID_SCHEMES = ("sp", "mup_naive", "mup_sgd", "mup_flat", "mup_blockwise",
                 "mup_blockwise_faithful")

# Yang et al. (2022, Appendix B) treat normalization gains as input weights to a scalar
# input, so under Adam their learning rate does not scale with width. mup_naive gives
# RMSNorm gains base_lr / NORM_REF at every width, which equals the hidden rate base_lr / d
# at d = NORM_REF.
NORM_REF = 256

# Ablation variants of block-wise μP: disable one SSM-specific correction at a time
# by reverting that component to its naive μP value.
# Valid values for the `ablate` argument:
#   None       - full block-wise (all corrections active)
#   "B_init"   - naive σ_B init (1/sqrt(d_model)) instead of sqrt(N_x/N_u)
#   "C_init"   - naive σ_C init (1/sqrt(d_model)) instead of 1/sqrt(N_x*N_u)
#   "B_lr"     - naive η_B (base_lr/d_model) instead of base_lr*sqrt(N_x)/N_u
#   "C_lr"     - naive η_C (base_lr/d_model) instead of base_lr/(N_x*sqrt(N_u))
#   "A_lr"     - naive η_A (base_lr/d_model) instead of base_lr/d_inner
VALID_ABLATE = (None, "B_init", "C_init", "B_lr", "C_lr", "A_lr")


def _reinit_dt_bias(model: nn.Module) -> None:
    """Re-apply inverse-softplus dt_proj.bias init for all SelectiveScan modules."""
    for module in model.modules():
        if isinstance(module, SelectiveScan):
            with torch.no_grad():
                dt_init = torch.exp(
                    torch.rand(module.d_inner)
                    * (math.log(0.1) - math.log(0.001))
                    + math.log(0.001)
                )
                module.dt_proj.bias.copy_(
                    dt_init + torch.log(-torch.expm1(-dt_init))
                )


def apply_parameterization(
    model: nn.Module,
    scheme: str,
    config: ModelConfig,
    ablate: str | None = None,
) -> None:
    """Re-initialize model weights according to the specified parameterization scheme.

    Must be called after model construction. Modifies weights in-place.

    Args:
        model: HybridLM instance.
        scheme: One of "sp", "mup_naive", "mup_blockwise".
        config: The ModelConfig used to build the model.
        ablate: Only used with scheme="mup_blockwise". See VALID_ABLATE.
    """
    if scheme not in VALID_SCHEMES:
        raise ValueError(f"scheme must be one of {VALID_SCHEMES}, got '{scheme}'")
    if ablate not in VALID_ABLATE:
        raise ValueError(f"ablate must be one of {VALID_ABLATE}, got '{ablate}'")
    if ablate is not None and scheme not in ("mup_blockwise", "mup_blockwise_faithful"):
        raise ValueError(
            f"ablate='{ablate}' is only valid with scheme='mup_blockwise' or 'mup_blockwise_faithful'"
        )
    assert not config.tie_embeddings, (
        "tie_embeddings must be False for parameterization experiments "
        "(μP requires separate embedding and lm_head initialization)"
    )

    d = config.d_model

    if scheme == "sp":
        _init_sp(model, config)
    elif scheme in ("mup_naive", "mup_sgd", "mup_flat"):
        # muP's initialization is optimizer-independent; only Table 3's
        # learning-rate column differs between the SGD and Adam variants.
        _init_mup_naive(model, d)
    elif scheme in ("mup_blockwise", "mup_blockwise_faithful"):
        # Init is identical for both legacy and faithful (Vankadara σ_B/σ_C
        # init formulas are width-anchored already; only the LRs differ).
        _init_mup_blockwise(model, config, ablate=ablate)
    # Always re-apply dt_proj.bias init (it gets clobbered by the above)
    _reinit_dt_bias(model)


def _init_sp(model: nn.Module, config: ModelConfig) -> None:
    """Standard Parameterization: LeCun init, N(0, 1/sqrt(fan_in))."""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            fan_in = module.weight.shape[1]
            nn.init.normal_(module.weight, std=1.0 / math.sqrt(fan_in))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            fan_in = module.weight.shape[1]
            nn.init.normal_(module.weight, std=1.0 / math.sqrt(fan_in))
        elif isinstance(module, SelectiveScan):
            # A_log: keep random init (will be exponentiated and negated)
            # D: ones
            nn.init.ones_(module.D)


def _init_mup_naive(model: nn.Module, d: int) -> None:
    """Naïve μP: Embedding N(0,1), all hidden Linear 1/sqrt(d), lm_head zeros."""
    std = 1.0 / math.sqrt(d)
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=1.0)
        elif isinstance(module, nn.Linear):
            if name.endswith("lm_head"):
                nn.init.zeros_(module.weight)
            else:
                nn.init.normal_(module.weight, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, SelectiveScan):
            nn.init.ones_(module.D)


def _init_mup_blockwise(
    model: nn.Module, config: ModelConfig, ablate: str | None = None,
) -> None:
    """Block-wise μP + μP-SSM: Transformer params follow μP, Mamba params follow μP-SSM.

    If ablate is set, one SSM-specific init correction is reverted to naive μP.
    """
    d = config.d_model
    N_x = config.ssm_d_state
    d_inner = d * config.ssm_expand

    # Embedding: N(0, 1)
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=1.0)

    # LM head: zeros
    for name, module in model.named_modules():
        if name.endswith("lm_head") and isinstance(module, nn.Linear):
            nn.init.zeros_(module.weight)

    # Per-block init
    for module in model.modules():
        if isinstance(module, TransformerBlock):
            _init_transformer_mup(module, d)
        elif isinstance(module, MambaBlock):
            _init_mamba_mup_ssm(module, d, N_x, d_inner, ablate=ablate)


def _init_transformer_mup(block: TransformerBlock, d: int) -> None:
    """μP init for a Transformer block."""
    std_qkv = 1.0 / math.sqrt(d)
    std_o = 1.0 / d

    # Attention projections
    nn.init.normal_(block.attn.wq.weight, std=std_qkv)
    nn.init.normal_(block.attn.wk.weight, std=std_qkv)
    nn.init.normal_(block.attn.wv.weight, std=std_qkv)
    nn.init.normal_(block.attn.wo.weight, std=std_o)

    # FFN: gate/up are input projections (1/sqrt(d)), down is output (1/d)
    nn.init.normal_(block.ffn.w_gate.weight, std=std_qkv)
    nn.init.normal_(block.ffn.w_up.weight, std=std_qkv)
    nn.init.normal_(block.ffn.w_down.weight, std=std_o)


def _init_mamba_mup_ssm(
    block: MambaBlock,
    d: int,
    N_x: int,
    d_inner: int,
    ablate: str | None = None,
) -> None:
    """μP-SSM init for a Mamba block.

    N_u = d_inner (the SSM operating width after expand).
    """
    N_u = d_inner

    # in_proj: input projection from d_model -> 2*d_inner
    nn.init.normal_(block.in_proj.weight, std=1.0 / math.sqrt(d))

    # out_proj: output projection from d_inner -> d_model
    nn.init.normal_(block.out_proj.weight, std=1.0 / d)

    ssm = block.ssm

    # B and C projections (ablatable: revert to naive μP init = 1/sqrt(d))
    std_B = (1.0 / math.sqrt(d)) if ablate == "B_init" else math.sqrt(N_x / N_u)
    std_C = (1.0 / math.sqrt(d)) if ablate == "C_init" else 1.0 / math.sqrt(N_x * N_u)

    if ssm.split_projections:
        nn.init.normal_(ssm.dt_input_proj.weight, std=1.0 / math.sqrt(d_inner))
        nn.init.normal_(ssm.B_proj.weight, std=std_B)
        nn.init.normal_(ssm.C_proj.weight, std=std_C)
    else:
        # Monolithic x_proj: rows [0:dt_rank] are dt, [dt_rank:dt_rank+N] are B, rest are C
        with torch.no_grad():
            dt_rank = ssm.dt_rank
            N = ssm.d_state
            # dt rows
            nn.init.normal_(
                ssm.x_proj.weight[:dt_rank],
                std=1.0 / math.sqrt(d_inner),
            )
            # B rows
            nn.init.normal_(
                ssm.x_proj.weight[dt_rank : dt_rank + N],
                std=std_B,
            )
            # C rows
            nn.init.normal_(
                ssm.x_proj.weight[dt_rank + N :],
                std=std_C,
            )

    # dt_proj
    nn.init.normal_(ssm.dt_proj.weight, std=1.0 / math.sqrt(d_inner))

    # D: ones (skip connection)
    nn.init.ones_(ssm.D)


# ---------------------------------------------------------------------------
# Optimizer parameter groups
# ---------------------------------------------------------------------------


def build_param_groups(
    model: nn.Module,
    scheme: str,
    base_lr: float,
    config: ModelConfig,
    a_lr_mult: float | None = None,
    ablate: str | None = None,
    vankadara_faithful: bool = False,
    n_u_ref: int = 512,
) -> list[dict]:
    """Build AdamW parameter groups with per-component LR scaling.

    Args:
        model: HybridLM instance.
        scheme: One of "sp", "mup_naive", "mup_blockwise".
        base_lr: Base learning rate (η_base).
        config: The ModelConfig used to build the model.
        a_lr_mult: Optional A_log LR multiplier (only used by mup_blockwise).
            When None, A_log LR defaults to base_lr / d_inner.
            When provided, A_log LR = base_lr * a_lr_mult.
        ablate: Only used with scheme="mup_blockwise". See VALID_ABLATE.
        vankadara_faithful: When True, use Vankadara et al. 2024 Table 1 exact
            Theta-scalings anchored at n_u_ref:
                η_A = base_lr × (N_u / n_u_ref)      — Θ(N_u)
                η_B = base_lr × √(n_u_ref / N_u)     — Θ(1/√N_u)
                η_C = base_lr × √(n_u_ref / N_u) / N_x  — Θ(1/(N_x × √N_u))
            When False (default, legacy), use the original approximation that
            differs from Vankadara's prescription for η_A and η_B.
        n_u_ref: Reference SSM operating width for Vankadara anchoring.
            Default 512 (= d_model=256 × ssm_expand=2, our proxy width).

    Returns:
        List of dicts suitable for torch.optim.AdamW.
    """
    if scheme not in VALID_SCHEMES:
        raise ValueError(f"scheme must be one of {VALID_SCHEMES}, got '{scheme}'")
    if ablate not in VALID_ABLATE:
        raise ValueError(f"ablate must be one of {VALID_ABLATE}, got '{ablate}'")

    d = config.d_model
    N_x = config.ssm_d_state
    d_inner = d * config.ssm_expand

    if scheme == "sp":
        return _param_groups_sp(model, base_lr)
    elif scheme == "mup_naive":
        return _param_groups_mup_naive(model, base_lr, d)
    elif scheme == "mup_sgd":
        return _param_groups_mup_sgd(model, base_lr, d)
    elif scheme == "mup_flat":
        return _param_groups_mup_flat(model, base_lr)
    elif scheme == "mup_blockwise_faithful":
        # Force faithful Vankadara prescription regardless of caller-supplied flag.
        return _param_groups_mup_blockwise(
            model, base_lr, d, N_x, d_inner, a_lr_mult, ablate=ablate,
            vankadara_faithful=True, n_u_ref=n_u_ref,
        )
    else:  # mup_blockwise (legacy)
        return _param_groups_mup_blockwise(
            model, base_lr, d, N_x, d_inner, a_lr_mult, ablate=ablate,
            vankadara_faithful=vankadara_faithful, n_u_ref=n_u_ref,
        )


def _is_no_decay(name: str) -> bool:
    """Check if a parameter should have zero weight decay."""
    no_decay = {"bias", "norm", "D", "A_log", "A_imag"}
    basename = name.split(".")[-1]
    return basename in no_decay or "norm" in name


# NOTE: the `weight_decay: 0.1` entries below OVERRIDE whatever is passed to
# AdamW(..., weight_decay=...). A group's own key wins; the optimizer argument only
# fills groups that omit it. So every decay group trains at 0.1, whatever a caller
# passes to AdamW or records, and AdamW's 0.01 default never applies. To use a
# different value, change it here, or the run and its record will disagree.
def _param_groups_sp(model: nn.Module, base_lr: float) -> list[dict]:
    """SP: single LR for all params, with weight_decay split."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_no_decay(name):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "lr": base_lr, "weight_decay": 0.1})
    if no_decay:
        groups.append({"params": no_decay, "lr": base_lr, "weight_decay": 0.0})
    return groups


def _norm_gain_ids(model: nn.Module) -> set[int]:
    """RMSNorm gains: this repo's RMSNorm and fla's gated variant in GLA blocks."""
    return {id(m.weight) for m in model.modules()
            if "RMSNorm" in type(m).__name__ and isinstance(getattr(m, "weight", None), nn.Parameter)}


def _param_groups_mup_naive(
    model: nn.Module,
    base_lr: float,
    d: int,
) -> list[dict]:
    """Naïve μP: embedding at lr; lm_head and hidden params at lr/d; RMSNorm gains at
    lr/NORM_REF at every width (width-independent, Yang et al. 2022 Appendix B)."""
    norm_ids = _norm_gain_ids(model)
    embed_params = []
    lm_head_params = []
    hidden_decay = []
    hidden_no_decay = []
    norm_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "token_embed" in name:
            embed_params.append(p)
        elif "lm_head" in name:
            lm_head_params.append(p)
        elif id(p) in norm_ids:
            norm_params.append(p)
        elif _is_no_decay(name):
            hidden_no_decay.append(p)
        else:
            hidden_decay.append(p)

    lr_hidden = base_lr / d
    groups = []
    if embed_params:
        groups.append({"params": embed_params, "lr": base_lr, "weight_decay": 0.0})
    if lm_head_params:
        groups.append({"params": lm_head_params, "lr": lr_hidden, "weight_decay": 0.0})
    if hidden_decay:
        groups.append({"params": hidden_decay, "lr": lr_hidden, "weight_decay": 0.1})
    if hidden_no_decay:
        groups.append({"params": hidden_no_decay, "lr": lr_hidden, "weight_decay": 0.0})
    if norm_params:
        groups.append({"params": norm_params, "lr": base_lr / NORM_REF, "weight_decay": 0.0})
    return groups


def _param_groups_mup_flat(model: nn.Module, base_lr: float) -> list[dict]:
    """muP initialization with NO per-layer learning-rate scaling.

    The cell missing from the scheme table. ``sp`` pairs SP init with one flat LR
    and ``mup_naive`` pairs muP init with Table 3's Adam column, so init and LR
    rule move together and nothing separates them: we cannot say whether AdamW
    transfers because of the 1/fan_in hidden LR or because g/sqrt(v) already
    normalizes per element. This scheme holds the init and removes the LR rule.

    If the optimum still transfers across width here, the per-element second
    moment is doing the width correction on its own, which is the mechanism claim
    stated as an ablation rather than as an interpretation.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if (_is_no_decay(name) or "token_embed" in name or "lm_head" in name)
         else decay).append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "lr": base_lr, "weight_decay": 0.1})
    if no_decay:
        groups.append({"params": no_decay, "lr": base_lr, "weight_decay": 0.0})
    return groups


def _param_groups_mup_sgd(
    model: nn.Module,
    base_lr: float,
    d: int,
) -> list[dict]:
    """muP's SGD column (Yang et al. 2022, Table 3), not its Adam column.

    Table 3 gives different learning-rate width scalings per optimizer:

        parameter class            SGD        Adam
        input weights & biases     fan_out    1
        output weights             1/fan_in   1/fan_in
        hidden weights             1          1/fan_in

    ``_param_groups_mup_naive`` implements the Adam column, and until now it was
    the only muP scheme available, so every SGD ablation ran Adam-column scaling
    under an SGD optimizer. The two are close to a relabelling of the base LR --
    naive at base_lr eta gives the same embedding and hidden LRs as this scheme
    at eta/d -- which means an optimum that is width-invariant here would appear
    to shift *linearly with width* there. That is what our SGD sweeps report, so
    the two accounts have to be separated by measurement.

    They are not exactly a relabelling: lm_head is base_lr/d under naive and
    base_lr/d^2 here, so this is a real scheme rather than a rescaled axis.
    """
    embed_params = []
    lm_head_params = []
    hidden_decay = []
    hidden_no_decay = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "token_embed" in name:
            embed_params.append(p)
        elif "lm_head" in name:
            lm_head_params.append(p)
        elif _is_no_decay(name):
            hidden_no_decay.append(p)
        else:
            hidden_decay.append(p)

    groups = []
    if embed_params:   # input weights: eta * fan_out
        groups.append({"params": embed_params, "lr": base_lr * d, "weight_decay": 0.0})
    if lm_head_params:  # output weights: eta / fan_in
        groups.append({"params": lm_head_params, "lr": base_lr / d, "weight_decay": 0.0})
    if hidden_decay:    # hidden weights: eta, no width scaling
        groups.append({"params": hidden_decay, "lr": base_lr, "weight_decay": 0.1})
    if hidden_no_decay:
        groups.append({"params": hidden_no_decay, "lr": base_lr, "weight_decay": 0.0})
    return groups


def _param_groups_mup_blockwise(
    model: nn.Module,
    base_lr: float,
    d: int,
    N_x: int,
    d_inner: int,
    a_lr_mult: float | None = None,
    ablate: str | None = None,
    vankadara_faithful: bool = False,
    n_u_ref: int = 512,
) -> list[dict]:
    """Block-wise μP + μP-SSM with per-component LR scaling.

    If ablate is set, one SSM-specific LR correction is reverted to naive μP (base_lr/d).
    If vankadara_faithful=True, use Vankadara et al. 2024 Table 1 Theta-scalings
    anchored at n_u_ref (Θ(N_u) for η_A, Θ(1/√N_u) for η_B, Θ(1/(N_x√N_u)) for η_C).
    """
    N_u = d_inner

    # Collectors
    embed_params = []
    lm_head_params = []
    # Transformer params
    transformer_decay = []
    transformer_no_decay = []
    # Mamba per-component
    mamba_B_params = []
    mamba_C_params = []
    mamba_A_params = []
    mamba_inout_dt_decay = []
    mamba_no_decay = []  # D, norm, bias

    # Track which params are assigned to avoid duplicates
    assigned = set()

    # Embedding and lm_head
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "token_embed" in name:
            embed_params.append(p)
            assigned.add(id(p))
        elif "lm_head" in name:
            lm_head_params.append(p)
            assigned.add(id(p))

    # Per-block params
    for name, module in model.named_modules():
        if isinstance(module, (TransformerBlock, FFNBlock, AttentionBlock)):
            for pname, p in module.named_parameters():
                if not p.requires_grad or id(p) in assigned:
                    continue
                assigned.add(id(p))
                if _is_no_decay(pname):
                    transformer_no_decay.append(p)
                else:
                    transformer_decay.append(p)

        elif isinstance(module, MambaBlock):
            ssm = module.ssm
            for pname, p in module.named_parameters():
                if not p.requires_grad or id(p) in assigned:
                    continue
                assigned.add(id(p))

                # Classify Mamba parameters
                if pname == "ssm.A_log" or pname.endswith(".A_log"):
                    mamba_A_params.append(p)
                elif ssm.split_projections and (
                    pname == "ssm.B_proj.weight" or pname.endswith(".B_proj.weight")
                ):
                    mamba_B_params.append(p)
                elif ssm.split_projections and (
                    pname == "ssm.C_proj.weight" or pname.endswith(".C_proj.weight")
                ):
                    mamba_C_params.append(p)
                elif not ssm.split_projections and (
                    pname == "ssm.x_proj.weight" or pname.endswith(".x_proj.weight")
                ):
                    # Monolithic x_proj — treat as a hidden projection at lr/d_inner
                    mamba_inout_dt_decay.append(p)
                elif _is_no_decay(pname):
                    mamba_no_decay.append(p)
                else:
                    # in_proj, out_proj, dt_proj, dt_input_proj, conv weights
                    mamba_inout_dt_decay.append(p)

        elif Mamba2Block is not None and isinstance(module, Mamba2Block):
            for pname, p in module.named_parameters():
                if not p.requires_grad or id(p) in assigned:
                    continue
                assigned.add(id(p))
                if "A_log" in pname:
                    mamba_A_params.append(p)
                elif _is_no_decay(pname):
                    mamba_no_decay.append(p)
                else:
                    mamba_inout_dt_decay.append(p)

    # Remaining params (final_norm, etc.)
    remaining_no_decay = []
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in assigned:
            continue
        assigned.add(id(p))
        remaining_no_decay.append(p)

    # Build groups
    lr_transformer = base_lr / d
    lr_mamba_inout = base_lr / d_inner
    # Ablation: revert SSM-specific LR to naive μP (base_lr / d_model)
    lr_naive_hidden = base_lr / d

    if vankadara_faithful:
        # Vankadara et al. (NeurIPS 2024) Table 1 exact Theta-scalings, anchored at n_u_ref.
        # At w=n_u_ref: all three equal base_lr (modulo N_x factor for η_C).
        # At wider widths: η_A grows linearly; η_B and η_C shrink as 1/√N_u.
        scale_B = math.sqrt(n_u_ref / N_u)       # Θ(1/√N_u)
        scale_C = math.sqrt(n_u_ref / N_u) / N_x # Θ(1/(N_x × √N_u))
        scale_A = N_u / n_u_ref                  # Θ(N_u)
        lr_B = lr_naive_hidden if ablate == "B_lr" else base_lr * scale_B
        lr_C = lr_naive_hidden if ablate == "C_lr" else base_lr * scale_C
        if ablate == "A_lr":
            lr_A = lr_naive_hidden
        elif a_lr_mult is not None:
            lr_A = base_lr * a_lr_mult
        else:
            lr_A = base_lr * scale_A
    else:
        # Legacy (original) implementation. Differs from Vankadara's Table 1:
        #   η_B has an extra 1/√N_u factor (too small); η_A is 1/N_u instead of N_u.
        # Retained for backward compatibility with prior experiments.
        lr_B = lr_naive_hidden if ablate == "B_lr" else base_lr * math.sqrt(N_x) / N_u
        lr_C = lr_naive_hidden if ablate == "C_lr" else base_lr / (N_x * math.sqrt(N_u))
        if ablate == "A_lr":
            lr_A = lr_naive_hidden
        elif a_lr_mult is not None:
            lr_A = base_lr * a_lr_mult
        else:
            lr_A = base_lr / d_inner

    lr_lm_head = base_lr / d

    groups = []
    if embed_params:
        groups.append({"params": embed_params, "lr": base_lr, "weight_decay": 0.0})
    if lm_head_params:
        groups.append({"params": lm_head_params, "lr": lr_lm_head, "weight_decay": 0.0})
    if transformer_decay:
        groups.append({"params": transformer_decay, "lr": lr_transformer, "weight_decay": 0.1})
    if transformer_no_decay:
        groups.append({"params": transformer_no_decay, "lr": lr_transformer, "weight_decay": 0.0})
    if mamba_B_params:
        groups.append({"params": mamba_B_params, "lr": lr_B, "weight_decay": 0.0})
    if mamba_C_params:
        groups.append({"params": mamba_C_params, "lr": lr_C, "weight_decay": 0.0})
    if mamba_A_params:
        groups.append({"params": mamba_A_params, "lr": lr_A, "weight_decay": 0.0})
    if mamba_inout_dt_decay:
        groups.append({"params": mamba_inout_dt_decay, "lr": lr_mamba_inout, "weight_decay": 0.1})
    if mamba_no_decay:
        groups.append({"params": mamba_no_decay, "lr": lr_mamba_inout, "weight_decay": 0.0})
    if remaining_no_decay:
        groups.append({"params": remaining_no_decay, "lr": lr_transformer, "weight_decay": 0.0})
    return groups
