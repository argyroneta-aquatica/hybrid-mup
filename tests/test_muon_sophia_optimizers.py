"""Integration tests for the vendored Muon + SophiaG optimizers.

Validates the two risky pieces of scripts/comments/optimizers/run.py:
  * Muon param partition — 2D matmul weights (nn.Linear) go to Muon; SSM A_log
    (also 2D but NOT a matmul weight), embeddings, and lm_head go to aux AdamW.
    Also checks the strict key-set assertions in SingleDeviceMuonWithAuxAdam.
  * Sophia — build_optimizer flags needs_hessian, and the GNB step(bs) +
    update_hessian sequence runs and moves parameters.

Small depth so it runs on CPU in a couple seconds.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "opt_runner", REPO / "scripts" / "comments" / "optimizers" / "run.py"
)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

from parameterization.config_builder import build_phase2b_model_config
from parameterization.schemes import apply_parameterization
from model.hybrid_lm import HybridLM


def _small_model(depth=2, width=256, vocab=512):
    cfg = build_phase2b_model_config(
        arch="MHMH", depth=depth, width=width, vocab_size=vocab,
        depth_scaling=False, hybrid_mode="parallel", hybrid_merge="add",
        ssm_split_projections=False,
    )
    model = HybridLM(cfg)
    apply_parameterization(model, runner.SCHEME, cfg)
    return model, cfg


def _batch(vocab, b=4, t=16):
    torch.manual_seed(0)
    x = torch.randint(0, vocab, (b, t))
    y = torch.randint(0, vocab, (b, t))
    return x, y


def test_muon_partition_excludes_ssm_and_head():
    model, cfg = _small_model()
    groups = runner._build_muon_param_groups(model, cfg, base_lr=0.02)

    muon_groups = [g for g in groups if g["use_muon"]]
    adam_groups = [g for g in groups if not g["use_muon"]]
    assert len(muon_groups) == 1
    assert adam_groups, "must have at least one auxiliary AdamW group"

    # Strict key-sets required by SingleDeviceMuonWithAuxAdam.
    for g in muon_groups:
        assert set(g.keys()) == {"params", "lr", "momentum", "weight_decay", "use_muon"}
    for g in adam_groups:
        assert set(g.keys()) == {"params", "lr", "betas", "eps", "weight_decay", "use_muon"}

    muon_param_ids = {id(p) for p in muon_groups[0]["params"]}

    # A_log (2D but not a matmul weight) must NOT be orthogonalized by Muon.
    a_logs = [p for n, p in model.named_parameters() if n.endswith("A_log")]
    assert a_logs, "expected SSM A_log params in MHMH"
    for p in a_logs:
        assert id(p) not in muon_param_ids, "A_log leaked into the Muon group"

    # Embedding + lm_head go to aux AdamW, not Muon.
    assert id(model.token_embed.weight) not in muon_param_ids
    assert id(model.lm_head.weight) not in muon_param_ids

    # Every trainable param is assigned exactly once.
    all_assigned = [id(p) for g in groups for p in g["params"]]
    assert len(all_assigned) == len(set(all_assigned)), "a param appears in >1 group"
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert set(all_assigned) == trainable


def test_muon_optimizer_steps_and_updates():
    model, cfg = _small_model()
    opt, needs_hessian = runner.build_optimizer("muon", model, cfg, base_lr=0.02)
    assert needs_hessian is False

    # A Muon-managed hidden weight should move. Note: under mup_naive the lm_head is
    # zero-initialized, so on step 1 every upstream gradient is exactly zero (it
    # backprops through the zero head) — only the head moves. Hidden weights start
    # moving on step 2+, so we take a few steps here.
    w = next(mod.weight for _, mod in model.named_modules()
             if isinstance(mod, nn.Linear) and mod is not model.lm_head)
    before = w.detach().clone()

    x, y = _batch(cfg.vocab_size)
    for _ in range(5):
        loss = model(x, targets=y)["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
    assert not torch.allclose(before, w.detach()), "Muon did not update the hidden weight"


def test_sophia_hessian_hook_runs():
    model, cfg = _small_model()
    opt, needs_hessian = runner.build_optimizer("sophia", model, cfg, base_lr=0.01)
    assert needs_hessian is True

    p0 = next(model.parameters())
    before = p0.detach().clone()

    x, y = _batch(cfg.vocab_size)
    bs = x.numel()
    for step in range(runner.HESS_INTERVAL):
        loss = model(x, targets=y)["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step(bs=bs)
        assert torch.isfinite(loss)
        if step % runner.HESS_INTERVAL == runner.HESS_INTERVAL - 1:
            logits = model(x)["logits"]
            y_s = torch.distributions.Categorical(logits=logits).sample()
            lh = F.cross_entropy(logits.view(-1, logits.size(-1)), y_s.view(-1),
                                 ignore_index=-1)
            opt.zero_grad()
            lh.backward()
            opt.update_hessian()
            opt.zero_grad()

    # hessian EMA populated for at least one param, and params moved
    hess_seen = any("hessian" in opt.state[p] for p in opt.state)
    assert hess_seen, "update_hessian did not populate optimizer state"
    assert not torch.allclose(before, p0.detach())
