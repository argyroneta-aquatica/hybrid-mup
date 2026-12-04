"""Unit tests for each block type."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch

from model.blocks.hybrid_block import HybridBlock
from model.blocks.mamba_block import MambaBlock
from model.blocks.s4_block import S4Block
from model.blocks.transformer_block import TransformerBlock
from model.config import ModelConfig
from model.layers.rope import precompute_freqs_cis

B, L, D = 2, 128, 768


@pytest.fixture
def config():
    return ModelConfig(d_model=D, n_heads=12, n_kv_heads=4, max_seq_len=512)


@pytest.fixture
def freqs_cis(config):
    return precompute_freqs_cis(config.head_dim, 512)


@pytest.fixture
def causal_mask():
    mask = torch.tril(torch.ones(L, L, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
    return mask


class TestTransformerBlock:
    def test_output_shape(self, config, freqs_cis, causal_mask):
        block = TransformerBlock(config, layer_idx=0)
        x = torch.randn(B, L, D)
        out, cache = block(x, freqs_cis=freqs_cis[:L], mask=causal_mask)
        assert out.shape == (B, L, D)
        assert cache is not None
        assert "kv_cache" in cache

    def test_gradient_flows(self, config, freqs_cis, causal_mask):
        block = TransformerBlock(config, layer_idx=0)
        x = torch.randn(B, L, D, requires_grad=True)
        out, _ = block(x, freqs_cis=freqs_cis[:L], mask=causal_mask)
        out.sum().backward()
        assert x.grad is not None
        assert x.grad.shape == (B, L, D)

    def test_cache_works(self, config, freqs_cis):
        block = TransformerBlock(config, layer_idx=0)
        x = torch.randn(1, 1, D)
        # First token
        out, cache = block(x, freqs_cis=freqs_cis[:1], inference_cache={})
        assert cache is not None
        assert "kv_cache" in cache
        k, v = cache["kv_cache"]
        assert k.shape[1] == 1
        # Second token
        out2, cache2 = block(x, freqs_cis=freqs_cis[1:2], inference_cache=cache)
        k2, v2 = cache2["kv_cache"]
        assert k2.shape[1] == 2


class TestMambaBlock:
    def test_output_shape(self, config):
        block = MambaBlock(config, layer_idx=0)
        x = torch.randn(B, L, D)
        out, cache = block(x)
        assert out.shape == (B, L, D)
        assert cache is not None
        assert "conv_state" in cache
        assert "ssm_state" in cache

    def test_gradient_flows(self, config):
        block = MambaBlock(config, layer_idx=0)
        x = torch.randn(B, L, D, requires_grad=True)
        out, _ = block(x)
        out.sum().backward()
        assert x.grad is not None

    def test_cache_works(self, config):
        block = MambaBlock(config, layer_idx=0)
        x = torch.randn(1, 1, D)
        out, cache = block(x, inference_cache={})
        assert cache is not None
        assert "conv_state" in cache
        assert "ssm_state" in cache


class TestS4Block:
    def test_output_shape(self, config):
        block = S4Block(config, layer_idx=0)
        x = torch.randn(B, L, D)
        out, cache = block(x)
        assert out.shape == (B, L, D)

    def test_gradient_flows(self, config):
        block = S4Block(config, layer_idx=0)
        x = torch.randn(B, L, D, requires_grad=True)
        out, _ = block(x)
        out.sum().backward()
        assert x.grad is not None

    def test_cache_works(self, config):
        block = S4Block(config, layer_idx=0)
        x = torch.randn(1, 1, D)
        out, cache = block(x, inference_cache={})
        assert cache is not None
        assert "ssm_state" in cache


class TestHybridBlock:
    @pytest.mark.parametrize("mode", ["parallel", "sequential"])
    @pytest.mark.parametrize("merge", ["add", "gate"])
    def test_output_shape(self, config, freqs_cis, causal_mask, mode, merge):
        cfg = ModelConfig(
            d_model=D, n_heads=12, n_kv_heads=4, max_seq_len=512,
            hybrid_mode=mode, hybrid_merge=merge,
        )
        block = HybridBlock(cfg, layer_idx=0)
        x = torch.randn(B, L, D)
        out, cache = block(x, freqs_cis=freqs_cis[:L], mask=causal_mask)
        assert out.shape == (B, L, D)

    def test_gradient_flows_parallel(self, config, freqs_cis, causal_mask):
        cfg = ModelConfig(
            d_model=D, n_heads=12, n_kv_heads=4, max_seq_len=512,
            hybrid_mode="parallel", hybrid_merge="add",
        )
        block = HybridBlock(cfg, layer_idx=0)
        x = torch.randn(B, L, D, requires_grad=True)
        out, _ = block(x, freqs_cis=freqs_cis[:L], mask=causal_mask)
        out.sum().backward()
        assert x.grad is not None
