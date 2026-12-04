"""Training entry point: config → train."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from data.collator import TokenCollator
from data.dataset import SyntheticDataset, TokenDataset
from model.config import ModelConfig, TrainConfig
from model.hybrid_lm import HybridLM
from training.trainer import Trainer
from utils.distributed import cleanup_distributed, is_main_process, setup_distributed, wrap_ddp
from utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description="Train hybrid LM")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data for testing")
    args = parser.parse_args()

    model_config = ModelConfig.from_yaml(args.config)
    train_config = TrainConfig.from_yaml(args.config)

    set_seed(train_config.seed)

    # Distributed setup
    if train_config.distributed:
        setup_distributed(train_config.backend)

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Data
    if args.synthetic:
        train_dataset = SyntheticDataset(
            vocab_size=model_config.vocab_size,
            seq_len=train_config.seq_len,
            n_samples=10000,
        )
        val_dataset = SyntheticDataset(
            vocab_size=model_config.vocab_size,
            seq_len=train_config.seq_len,
            n_samples=500,
        )
    else:
        data_path = Path(train_config.dataset_path)
        train_path = data_path / "train.bin"
        val_path = data_path / "val.bin"

        if not train_path.exists():
            print(f"Training data not found at {train_path}. Use --synthetic or prepare data first.")
            sys.exit(1)

        train_dataset = TokenDataset(train_path, seq_len=train_config.seq_len)
        val_dataset = TokenDataset(val_path, seq_len=train_config.seq_len) if val_path.exists() else None

    micro_bs = train_config.micro_batch_size or train_config.batch_size
    collator = TokenCollator()

    train_loader = DataLoader(
        train_dataset,
        batch_size=micro_bs,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=micro_bs,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

    # Model
    model = HybridLM(model_config)
    n_params = sum(p.numel() for p in model.parameters())
    if is_main_process():
        print(f"Model: {model_config.layer_pattern} ({model_config.n_layers} layers)")
        print(f"Parameters: {n_params:,} ({n_params / 1e6:.1f}M)")

    if train_config.distributed:
        model = wrap_ddp(model.to(device))

    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        model_config=model_config,
        train_config=train_config,
        device=device,
        resume_from=args.resume,
    )
    trainer.train()

    if train_config.distributed:
        cleanup_distributed()


if __name__ == "__main__":
    main()
