"""Memory-mapped token dataset for efficient training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenDataset(Dataset):
    """Memory-mapped dataset of pre-tokenized sequences.

    Expects a .bin file of uint16 or uint32 token IDs and reads
    contiguous chunks of seq_len + 1 tokens (input + target).
    """

    def __init__(self, data_path: str | Path, seq_len: int = 2048, dtype: str = "auto"):
        self.seq_len = seq_len
        data_path = Path(data_path)

        if data_path.suffix == ".bin":
            if dtype == "auto":
                # Check for .meta.json sidecar first
                meta_path = data_path.with_suffix(".meta.json")
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text())
                    np_dtype = np.dtype(meta["dtype"])
                else:
                    # Fallback heuristic: if file size is divisible by 4, assume uint32
                    file_size = data_path.stat().st_size
                    np_dtype = np.uint32 if file_size % 4 == 0 else np.uint16
            else:
                np_dtype = np.uint16 if dtype == "uint16" else np.uint32
            self.data = np.memmap(str(data_path), dtype=np_dtype, mode="r")
        elif data_path.suffix == ".npy":
            self.data = np.load(str(data_path), mmap_mode="r")
        else:
            raise ValueError(f"Unsupported file format: {data_path.suffix}")

        self.n_tokens = len(self.data)
        self.n_samples = (self.n_tokens - 1) // seq_len

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        chunk = torch.from_numpy(self.data[start:end].astype(np.int64))
        return {
            "input_ids": chunk[:-1],
            "targets": chunk[1:],
        }


class SyntheticDataset(Dataset):
    """Synthetic random token dataset for testing and smoke tests."""

    def __init__(self, vocab_size: int = 100257, seq_len: int = 2048, n_samples: int = 1000):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.n_samples = n_samples

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        tokens = torch.randint(0, self.vocab_size, (self.seq_len + 1,))
        return {
            "input_ids": tokens[:-1],
            "targets": tokens[1:],
        }
