"""Tests for the parameterization module."""

from __future__ import annotations

import math

import pytest
import torch

from model.config import ModelConfig
from model.hybrid_lm import HybridLM
from model.layers.selective_scan import SelectiveScan
from parameterization.config_builder import build_phase1_model_config, VALID_ARCHS, WIDTH_TABLE
from parameterization.hooks import ActivationRecorder
from parameterization.schemes import apply_parameterization, build_param_groups, VALID_SCHEMES


# ---- Config builder tests ----


class TestConfigBuilder:
    def test_valid_archs(self):
        for arch in VALID_ARCHS:
            config = build_phase1_model_config(arch, 128)
            assert config.layer_pattern == arch
            assert config.n_layers == 2

    def test_valid_widths(self):
        for width in WIDTH_TABLE:
            config = build_phase1_model_config("MT", width)
            assert config.d_model == width

    def test_tie_embeddings_false(self):
        config = build_phase1_model_config("MT", 128)
        assert config.tie_embeddings is False

    def test_mha_not_gqa(self):
        config = build_phase1_model_config("MT", 256)
        assert config.n_kv_heads == config.n_heads

    def test_d_ffn_explicit(self):
        config = build_phase1_model_config("MT", 512)
        assert config.d_ffn == 1408

    def test_split_projections(self):
        config = build_phase1_model_config("MT", 128, ssm_split_projections=True)
        assert config.ssm_split_projections is True

    def test_invalid_arch_raises(self):
        with pytest.raises(ValueError, match="arch must be one of"):
            build_phase1_model_config("XX", 128)

    def test_invalid_width_raises(self):
        with pytest.raises(ValueError, match="width must be one of"):
            build_phase1_model_config("MT", 100)


# ---- Split projections tests ----


class TestSplitProjections:
    def test_split_creates_separate_layers(self):
        config = build_phase1_model_config("MT", 128, ssm_split_projections=True)
        model = HybridLM(config)
        # Find SelectiveScan modules
        ssm_modules = [m for m in model.modules() if isinstance(m, SelectiveScan)]
        assert len(ssm_modules) >= 1
        ssm = ssm_modules[0]
        assert ssm.split_projections is True
        assert hasattr(ssm, "dt_input_proj")
        assert hasattr(ssm, "B_proj")
        assert hasattr(ssm, "C_proj")
        assert not hasattr(ssm, "x_proj")

    def test_nosplit_has_monolithic_x_proj(self):
        config = build_phase1_model_config("MT", 128, ssm_split_projections=False)
        model = HybridLM(config)
        ssm_modules = [m for m in model.modules() if isinstance(m, SelectiveScan)]
        ssm = ssm_modules[0]
        assert ssm.split_projections is False
        assert hasattr(ssm, "x_proj")
        assert not hasattr(ssm, "B_proj")

    def test_split_forward_matches_shape(self):
        """Split projections should produce same output shape as monolithic."""
        for split in [True, False]:
            config = build_phase1_model_config("MT", 128, ssm_split_projections=split)
            model = HybridLM(config)
            x = torch.randint(0, 1024, (2, 16))
            result = model(x)
            assert result["logits"].shape == (2, 16, 1024)

    def test_split_backward_works(self):
        config = build_phase1_model_config("MT", 128, ssm_split_projections=True)
        model = HybridLM(config)
        x = torch.randint(0, 1024, (2, 16))
        t = torch.randint(0, 1024, (2, 16))
        result = model(x, targets=t)
        result["loss"].backward()
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None


# ---- Parameterization schemes tests ----


class TestApplyParameterization:
    @pytest.mark.parametrize("scheme", VALID_SCHEMES)
    @pytest.mark.parametrize("arch", ["MT", "TM"])
    def test_apply_runs(self, scheme, arch):
        split = scheme == "mup_blockwise"
        config = build_phase1_model_config(arch, 128, ssm_split_projections=split)
        model = HybridLM(config)
        apply_parameterization(model, scheme, config)
        # Should not raise

    def test_sp_kaiming_init(self):
        config = build_phase1_model_config("MT", 256)
        model = HybridLM(config)
        apply_parameterization(model, "sp", config)
        # Check a Linear layer has roughly 1/sqrt(fan_in) std
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and module.weight.shape[1] == 256:
                expected_std = 1.0 / math.sqrt(256)
                actual_std = module.weight.std().item()
                assert abs(actual_std - expected_std) < 0.1 * expected_std
                break

    def test_mup_naive_lm_head_zeros(self):
        config = build_phase1_model_config("MT", 256)
        model = HybridLM(config)
        apply_parameterization(model, "mup_naive", config)
        assert model.lm_head.weight.abs().max().item() == 0.0

    def test_mup_naive_embed_std1(self):
        config = build_phase1_model_config("MT", 256)
        model = HybridLM(config)
        apply_parameterization(model, "mup_naive", config)
        std = model.token_embed.weight.std().item()
        assert 0.8 < std < 1.2  # Should be ~1.0

    def test_mup_blockwise_lm_head_zeros(self):
        config = build_phase1_model_config("MT", 256, ssm_split_projections=True)
        model = HybridLM(config)
        apply_parameterization(model, "mup_blockwise", config)
        assert model.lm_head.weight.abs().max().item() == 0.0

    def test_dt_bias_reinit(self):
        """dt_proj.bias should be re-initialized (inverse softplus of uniform [0.001, 0.1])."""
        for scheme in VALID_SCHEMES:
            split = scheme == "mup_blockwise"
            config = build_phase1_model_config("MT", 128, ssm_split_projections=split)
            model = HybridLM(config)
            apply_parameterization(model, scheme, config)
            for module in model.modules():
                if isinstance(module, SelectiveScan):
                    # dt_proj.bias should have been re-initialized
                    assert module.dt_proj.bias is not None
                    # Inverse softplus of [0.001, 0.1] gives values in ~[-6.9, -2.25]
                    bias = module.dt_proj.bias.detach()
                    assert bias.min().item() > -10.0
                    assert bias.max().item() < 0.0

    def test_tie_embeddings_asserts(self):
        config = ModelConfig(
            d_model=128, n_heads=4, vocab_size=1024,
            layer_pattern="MT", tie_embeddings=True, max_seq_len=256,
        )
        model = HybridLM(config)
        with pytest.raises(AssertionError, match="tie_embeddings must be False"):
            apply_parameterization(model, "sp", config)


# ---- Parameter groups tests ----


class TestBuildParamGroups:
    @pytest.mark.parametrize("scheme", VALID_SCHEMES)
    def test_all_params_covered(self, scheme):
        split = scheme == "mup_blockwise"
        config = build_phase1_model_config("MT", 256, ssm_split_projections=split)
        model = HybridLM(config)
        groups = build_param_groups(model, scheme, 0.01, config)

        # All trainable params should be in exactly one group
        grouped_ids = set()
        for g in groups:
            for p in g["params"]:
                assert id(p) not in grouped_ids, "Param in multiple groups"
                grouped_ids.add(id(p))

        trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
        assert grouped_ids == trainable_ids

    @pytest.mark.parametrize("scheme", VALID_SCHEMES)
    def test_optimizer_constructs(self, scheme):
        split = scheme == "mup_blockwise"
        config = build_phase1_model_config("MT", 256, ssm_split_projections=split)
        model = HybridLM(config)
        groups = build_param_groups(model, scheme, 0.01, config)
        optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        assert len(optimizer.param_groups) == len(groups)

    def test_sp_single_lr(self):
        config = build_phase1_model_config("MT", 256)
        model = HybridLM(config)
        groups = build_param_groups(model, "sp", 0.01, config)
        # All groups should have lr=0.01
        for g in groups:
            assert g["lr"] == 0.01

    def test_mup_naive_lr_scaling(self):
        config = build_phase1_model_config("MT", 256)
        model = HybridLM(config)
        groups = build_param_groups(model, "mup_naive", 0.01, config)
        # Embedding should have lr=0.01, hidden should have lr=0.01/256
        lrs = [g["lr"] for g in groups]
        assert 0.01 in lrs  # embedding
        expected_hidden = 0.01 / 256
        assert any(abs(lr - expected_hidden) < 1e-10 for lr in lrs)  # hidden

    def test_mup_blockwise_has_multiple_lrs(self):
        config = build_phase1_model_config("MT", 256, ssm_split_projections=True)
        model = HybridLM(config)
        groups = build_param_groups(model, "mup_blockwise", 0.01, config)
        lrs = {g["lr"] for g in groups}
        # Should have more than 2 distinct LRs
        assert len(lrs) >= 3


# ---- Activation hooks tests ----


class TestActivationRecorder:
    def test_records_6_points(self):
        config = build_phase1_model_config("MT", 128)
        model = HybridLM(config)
        recorder = ActivationRecorder(model)
        recorder.install()

        x = torch.randint(0, 1024, (2, 16))
        with torch.no_grad():
            model(x)

        acts = recorder.get_activations()
        assert "after_embed" in acts
        assert "block_0_pre_residual" in acts
        assert "block_0_output" in acts
        assert "block_1_pre_residual" in acts
        assert "block_1_output" in acts
        assert "logits" in acts
        assert len(acts) == 6

        recorder.remove()

    def test_shapes_correct(self):
        config = build_phase1_model_config("TM", 128)
        model = HybridLM(config)
        recorder = ActivationRecorder(model)
        recorder.install()

        B, L = 4, 32
        x = torch.randint(0, 1024, (B, L))
        with torch.no_grad():
            model(x)

        acts = recorder.get_activations()
        assert acts["after_embed"].shape == (B, L, 128)
        assert acts["block_0_output"].shape == (B, L, 128)
        assert acts["logits"].shape == (B, L, 1024)

        recorder.remove()

    def test_pre_residual_is_branch(self):
        """pre_residual should equal output - input (the branch contribution)."""
        config = build_phase1_model_config("MT", 128)
        model = HybridLM(config)
        recorder = ActivationRecorder(model)
        recorder.install()

        x = torch.randint(0, 1024, (2, 16))
        with torch.no_grad():
            model(x)

        acts = recorder.get_activations()
        # block_0_output = embed + pre_residual
        embed = acts["after_embed"]
        pre_res = acts["block_0_pre_residual"]
        output = acts["block_0_output"]
        assert torch.allclose(embed + pre_res, output, atol=1e-5)

        recorder.remove()

    def test_remove_cleans_up(self):
        config = build_phase1_model_config("MT", 128)
        model = HybridLM(config)
        recorder = ActivationRecorder(model)
        recorder.install()
        recorder.remove()
        assert len(recorder._hooks) == 0
