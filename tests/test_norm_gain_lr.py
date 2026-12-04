"""mup_naive's RMSNorm gain learning rate: width-independent (Yang et al. 2022, Appendix B)."""

from __future__ import annotations

import pytest

from model.hybrid_lm import HybridLM
from model.layers.rmsnorm import RMSNorm
from parameterization.config_builder import build_phase2a_model_config, build_phase2b_model_config
from parameterization.schemes import NORM_REF, apply_parameterization, build_param_groups

LR = 1.5


def _build(arch: str, width: int):
    if arch == "TT":
        config = build_phase2a_model_config(arch=arch, depth=2, width=width, vocab_size=512)
    else:
        config = build_phase2b_model_config(arch=arch, depth=4, width=width, vocab_size=512,
                                            hybrid_mode="parallel", hybrid_merge="add")
    model = HybridLM(config)
    apply_parameterization(model, "mup_naive", config)
    return model, config


def _by_param(groups):
    out = {}
    for g in groups:
        for p in g["params"]:
            assert id(p) not in out, "a parameter sits in two groups"
            out[id(p)] = (g["lr"], g["weight_decay"])
    return out


@pytest.mark.parametrize("arch", ["TT", "MHMH"])
@pytest.mark.parametrize("width", [256, 1024])
def test_norm_gains_are_width_independent(arch, width):
    model, config = _build(arch, width)
    lrs = _by_param(build_param_groups(model, "mup_naive", LR, config))
    assert set(lrs) == {id(p) for p in model.parameters() if p.requires_grad}
    norms = {id(m.weight) for m in model.modules() if isinstance(m, RMSNorm)}
    assert norms and {lrs[i] for i in norms} == {(LR / NORM_REF, 0.0)}
    # Everything that is not a gain or the embedding keeps the width-scaled rate.
    others = {lr for i, (lr, _) in lrs.items() if i not in norms} - {LR}
    assert others == {LR / config.d_model}
