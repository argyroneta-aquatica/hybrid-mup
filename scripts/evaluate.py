"""Evaluate a checkpoint on validation data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from data.collator import TokenCollator
from data.dataset import SyntheticDataset, TokenDataset
from evaluation.evaluator import evaluate
from model.config import ModelConfig, TrainConfig
from model.hybrid_lm import HybridLM
from utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Evaluate hybrid LM checkpoint")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()

    model_config = ModelConfig.from_yaml(args.config)
    train_config = TrainConfig.from_yaml(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = HybridLM(model_config)
    load_checkpoint(args.checkpoint, model, device=device)
    model = model.to(device)

    if args.synthetic:
        dataset = SyntheticDataset(
            vocab_size=model_config.vocab_size,
            seq_len=train_config.seq_len,
            n_samples=500,
        )
    else:
        val_path = Path(train_config.dataset_path) / "val.bin"
        dataset = TokenDataset(val_path, seq_len=train_config.seq_len)

    loader = DataLoader(
        dataset,
        batch_size=train_config.micro_batch_size or train_config.batch_size,
        shuffle=False,
        collate_fn=TokenCollator(),
    )

    results = evaluate(
        model, loader, device,
        max_batches=args.max_batches,
        dtype=train_config.dtype,
    )

    print(f"Loss: {results['loss']:.4f}")
    print(f"Perplexity: {results['perplexity']:.2f}")
    print(f"Batches: {results['n_batches']}")
    print(f"Tokens: {results['n_tokens']:,}")


if __name__ == "__main__":
    main()
