"""Config parsing tests."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import yaml

from model.config import ModelConfig, TrainConfig


class TestModelConfig:
    def test_defaults(self):
        config = ModelConfig()
        assert config.d_model == 768
        assert config.n_layers == 12  # len("TTTTTTTTTTTT")
        assert config.head_dim == 64  # 768 // 12

    def test_n_layers_from_pattern(self):
        config = ModelConfig(layer_pattern="MMMTMMMTMMMT")
        assert config.n_layers == 12

    def test_effective_kv_heads_default(self):
        config = ModelConfig(n_heads=12, n_kv_heads=None)
        assert config.effective_n_kv_heads == 12

    def test_effective_kv_heads_gqa(self):
        config = ModelConfig(n_heads=12, n_kv_heads=4)
        assert config.effective_n_kv_heads == 4

    def test_effective_d_ffn_auto(self):
        config = ModelConfig(d_model=768, d_ffn=None)
        d_ffn = config.effective_d_ffn
        assert d_ffn > 0
        assert d_ffn % 256 == 0

    def test_effective_dt_rank_auto(self):
        config = ModelConfig(d_model=768, ssm_dt_rank="auto")
        assert config.effective_dt_rank == 48  # 768 // 16

    def test_from_yaml(self, tmp_path):
        yaml_content = {
            "model": {
                "d_model": 512,
                "n_heads": 8,
                "layer_pattern": "TMTM",
                "vocab_size": 10000,
            }
        }
        path = tmp_path / "test.yaml"
        path.write_text(yaml.dump(yaml_content))

        config = ModelConfig.from_yaml(path)
        assert config.d_model == 512
        assert config.n_heads == 8
        assert config.layer_pattern == "TMTM"
        assert config.n_layers == 4

    def test_to_dict(self):
        config = ModelConfig(d_model=512, n_heads=8)
        d = config.to_dict()
        assert d["d_model"] == 512
        assert "layer_pattern" in d


class TestTrainConfig:
    def test_defaults(self):
        config = TrainConfig()
        assert config.lr == 3e-4
        assert config.batch_size == 32

    def test_from_yaml(self, tmp_path):
        yaml_content = {
            "training": {
                "lr": 1e-4,
                "batch_size": 64,
                "max_steps": 5000,
            }
        }
        path = tmp_path / "test.yaml"
        path.write_text(yaml.dump(yaml_content))

        config = TrainConfig.from_yaml(path)
        assert config.lr == 1e-4
        assert config.batch_size == 64
        assert config.max_steps == 5000
