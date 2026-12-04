"""Dataset and tokenizer tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
import torch

from data.collator import TokenCollator
from data.dataset import SyntheticDataset, TokenDataset


class TestSyntheticDataset:
    def test_length(self):
        ds = SyntheticDataset(vocab_size=100, seq_len=64, n_samples=50)
        assert len(ds) == 50

    def test_item_shapes(self):
        ds = SyntheticDataset(vocab_size=100, seq_len=64, n_samples=10)
        item = ds[0]
        assert item["input_ids"].shape == (64,)
        assert item["targets"].shape == (64,)

    def test_vocab_range(self):
        ds = SyntheticDataset(vocab_size=100, seq_len=64, n_samples=10)
        item = ds[0]
        assert item["input_ids"].max() < 100
        assert item["input_ids"].min() >= 0


class TestTokenDataset:
    def test_from_bin(self, tmp_path):
        # Create a small .bin file
        tokens = np.arange(1000, dtype=np.uint16)
        path = tmp_path / "test.bin"
        tokens.tofile(str(path))

        ds = TokenDataset(path, seq_len=64)
        assert len(ds) > 0
        item = ds[0]
        assert item["input_ids"].shape == (64,)
        assert item["targets"].shape == (64,)

    def test_target_is_shifted(self, tmp_path):
        tokens = np.arange(200, dtype=np.uint16)
        path = tmp_path / "test.bin"
        tokens.tofile(str(path))

        ds = TokenDataset(path, seq_len=64)
        item = ds[0]
        # Target should be input shifted by 1
        assert (item["targets"][:-1] == item["input_ids"][1:]).all()


class TestCollator:
    def test_collate(self):
        ds = SyntheticDataset(vocab_size=100, seq_len=64, n_samples=10)
        batch = [ds[i] for i in range(4)]
        collator = TokenCollator()
        result = collator(batch)
        assert result["input_ids"].shape == (4, 64)
        assert result["targets"].shape == (4, 64)
