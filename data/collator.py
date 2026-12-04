"""Batch collation for token datasets."""

from __future__ import annotations

import torch


class TokenCollator:
    """Collate fixed-length token samples into batches via stacking.

    All samples must have the same sequence length (as produced by
    TokenDataset and SyntheticDataset).
    """

    def __call__(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        input_ids = torch.stack([x["input_ids"] for x in batch])
        targets = torch.stack([x["targets"] for x in batch])
        return {"input_ids": input_ids, "targets": targets}
