"""Integration tests: full model forward pass, shapes, loss computation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch

from model.config import ModelConfig
from model.hybrid_lm import HybridLM

B, L = 2, 64
VOCAB = 256  # small vocab for fast tests
D = 128


def _make_config(**overrides) -> ModelConfig:
    defaults = dict(
        d_model=D, n_heads=4, n_kv_heads=2, vocab_size=VOCAB,
        max_seq_len=256, ssm_d_state=8, ssm_expand=2,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


class TestHybridLMForward:
    @pytest.mark.parametrize("pattern", ["TTTT", "MMMM", "SSSS", "TMSH", "MMMTMMMTMMMT"])
    def test_forward_shapes(self, pattern):
        config = _make_config(layer_pattern=pattern)
        model = HybridLM(config)
        input_ids = torch.randint(0, VOCAB, (B, L))
        result = model(input_ids)
        assert result["logits"].shape == (B, L, VOCAB)

    @pytest.mark.parametrize("pattern", ["TTTT", "MMMM", "TMSH"])
    def test_loss_computes(self, pattern):
        config = _make_config(layer_pattern=pattern)
        model = HybridLM(config)
        input_ids = torch.randint(0, VOCAB, (B, L))
        targets = torch.randint(0, VOCAB, (B, L))
        result = model(input_ids, targets=targets)
        assert "loss" in result
        assert result["loss"].dim() == 0  # scalar
        assert result["loss"].item() > 0

    @pytest.mark.parametrize("pattern", ["TTTT", "MMMM", "TMSH"])
    def test_backward_runs(self, pattern):
        config = _make_config(layer_pattern=pattern)
        model = HybridLM(config)
        input_ids = torch.randint(0, VOCAB, (B, L))
        targets = torch.randint(0, VOCAB, (B, L))
        result = model(input_ids, targets=targets)
        result["loss"].backward()
        # Check at least one parameter has gradients
        has_grad = any(p.grad is not None for p in model.parameters())
        assert has_grad

    def test_hybrid_parallel_block(self):
        config = _make_config(layer_pattern="HHHH", hybrid_mode="parallel", hybrid_merge="add")
        model = HybridLM(config)
        input_ids = torch.randint(0, VOCAB, (B, L))
        # Test inference (logits)
        result = model(input_ids)
        assert result["logits"].shape == (B, L, VOCAB)
        # Test training (loss)
        targets = torch.randint(0, VOCAB, (B, L))
        result = model(input_ids, targets=targets)
        result["loss"].backward()

    def test_hybrid_sequential_block(self):
        config = _make_config(layer_pattern="HH", hybrid_mode="sequential", hybrid_merge="add")
        model = HybridLM(config)
        input_ids = torch.randint(0, VOCAB, (B, L))
        result = model(input_ids)
        assert result["logits"].shape == (B, L, VOCAB)

    def test_hybrid_gate_merge(self):
        config = _make_config(layer_pattern="HH", hybrid_mode="parallel", hybrid_merge="gate")
        model = HybridLM(config)
        input_ids = torch.randint(0, VOCAB, (B, L))
        result = model(input_ids)
        assert result["logits"].shape == (B, L, VOCAB)

    def test_weight_tying(self):
        config = _make_config(layer_pattern="TT", tie_embeddings=True)
        model = HybridLM(config)
        input_ids = torch.randint(0, VOCAB, (1, 8))
        result = model(input_ids)
        # With tied weights, lm_head uses embedding weight
        assert result["logits"].shape == (1, 8, VOCAB)

    @pytest.mark.parametrize("pattern", ["TTTT", "MMMM", "TMSH"])
    def test_gradient_checkpointing_backward(self, pattern):
        config = _make_config(layer_pattern=pattern)
        model = HybridLM(config)
        model.gradient_checkpointing = True
        model.train()
        input_ids = torch.randint(0, VOCAB, (B, L))
        targets = torch.randint(0, VOCAB, (B, L))
        result = model(input_ids, targets=targets)
        result["loss"].backward()
        has_grad = any(p.grad is not None for p in model.parameters())
        assert has_grad

    @pytest.mark.parametrize("pattern", ["TTTT", "MMMM", "TMSH"])
    def test_gradient_checkpointing_eval_mode(self, pattern):
        config = _make_config(layer_pattern=pattern)
        model = HybridLM(config)
        model.gradient_checkpointing = True
        model.eval()
        input_ids = torch.randint(0, VOCAB, (B, L))
        with torch.no_grad():
            result = model(input_ids)
        assert result["logits"].shape == (B, L, VOCAB)

    def test_param_count_reasonable(self):
        config = _make_config(layer_pattern="MMMTMMMTMMMT")
        model = HybridLM(config)
        n_params = sum(p.numel() for p in model.parameters())
        # Rough check: with D=128, 12 layers, should be in millions not billions
        assert 1_000_000 < n_params < 100_000_000
