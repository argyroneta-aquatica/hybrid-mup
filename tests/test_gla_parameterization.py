"""Naive μP assigns GLA's params to the right groups without special-casing.

The claim under test: GLA needs NO special-casing in schemes.py because the
generic naive-μP classifier already maps GLA's params to the right groups —
  * every projection MATRIX (q/k/v/g/o_proj.weight + the two-stage decay-gate
    gk_proj.0.weight / gk_proj.1.weight) -> hidden group: LR = base/d, 1/√d init,
    weight_decay 0.1 (real fan_in-scaled matrices);
  * the gk bias and the gated-RMSNorm gain -> no-decay group: weight_decay 0
    (gate values are bias-like / width-independent).

Classification is checked against schemes._is_no_decay directly, so it stays
correct regardless of the exact fla parameter names (an earlier version matched
only "*_proj.weight" and missed gk_proj.0/1.weight — those are decay-group
matrices too; end-to-end verified on GPU with the real fla layer, 2026-07-24:
14 decay matrices + 4 no-decay params per GLA-hybrid at depth 4).

Requires flash-linear-attention (the hybrid-mup image); skips otherwise,
so it runs in CI-in-container and is a no-op locally. No GPU needed — the GLA
Linear layers and the param-group logic are CPU-only (the Triton kernel is only
exercised on a forward pass, which this test does not do).
"""
from __future__ import annotations

import math

import pytest

pytest.importorskip("fla", reason="GLA param-group test needs flash-linear-attention")

from model.hybrid_lm import HybridLM
from parameterization.config_builder import build_gla_hybrid_config
from parameterization.schemes import (
    apply_parameterization,
    build_param_groups,
    _is_no_decay,
)

BASE_LR = 1.0


def _param_group_lookup(groups):
    """param id -> (lr, weight_decay)."""
    out = {}
    for g in groups:
        for p in g["params"]:
            out[id(p)] = (g["lr"], g["weight_decay"])
    return out


@pytest.fixture(scope="module")
def gla_model_and_groups():
    config = build_gla_hybrid_config(depth=4, width=256)
    model = HybridLM(config)
    apply_parameterization(model, "mup_naive", config)
    groups = build_param_groups(model, "mup_naive", BASE_LR, config)
    return model, config, groups


def test_gla_pattern_places_g_and_t(gla_model_and_groups):
    _, config, _ = gla_model_and_groups
    assert config.layer_pattern == "GTGT"


def test_gla_weight_matrices_are_hidden_group(gla_model_and_groups):
    """Every GLA weight matrix -> decay group at LR base/d (fan_in-scaled)."""
    model, config, groups = gla_model_and_groups
    lut = _param_group_lookup(groups)
    lr_hidden = BASE_LR / config.d_model
    seen = 0
    for name, p in model.named_parameters():
        if ".gla." not in name or _is_no_decay(name):
            continue
        seen += 1
        lr, wd = lut[id(p)]
        assert p.ndim == 2, f"{name}: hidden-group GLA param should be a matrix"
        assert wd == pytest.approx(0.1), f"{name}: expected decay group, got wd={wd}"
        assert lr == pytest.approx(lr_hidden), f"{name}: lr {lr} != base/d {lr_hidden}"
    # 7 matrices per GLA block (q,k,v,g,gk.0,gk.1,o) × 2 GLA blocks in GTGT
    assert seen == 14, f"expected 14 GLA weight matrices in the hidden group, found {seen}"


def test_gla_bias_and_norm_gain_are_no_decay(gla_model_and_groups):
    """GLA gk bias + gated-RMSNorm gain -> no-decay group (gate values bias-like)."""
    model, _, groups = gla_model_and_groups
    lut = _param_group_lookup(groups)
    seen = 0
    for name, p in model.named_parameters():
        if ".gla." not in name or not _is_no_decay(name):
            continue
        seen += 1
        _, wd = lut[id(p)]
        assert wd == 0.0, f"{name}: no-decay GLA param has wd={wd}"
    # gk_proj.1.bias + g_norm_swish_gate.weight per GLA block × 2
    assert seen == 4, f"expected 4 GLA no-decay params, found {seen}"


def test_naive_init_scales_gla_matrices_by_inv_sqrt_d(gla_model_and_groups):
    model, config, _ = gla_model_and_groups
    expected_std = 1.0 / math.sqrt(config.d_model)
    for name, p in model.named_parameters():
        if ".gla." in name and not _is_no_decay(name) and p.ndim == 2:
            # naive μP re-inits every hidden Linear to N(0, 1/√d) (using d_model,
            # not per-matrix fan_in); check the sample std is in that ballpark.
            assert p.std().item() == pytest.approx(expected_std, rel=0.25), name
