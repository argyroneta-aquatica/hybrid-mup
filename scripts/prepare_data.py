"""Download and tokenize datasets from HuggingFace for training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tiktoken
from tqdm import tqdm

# Registry of supported datasets: name -> (HuggingFace path, text field)
DATASET_REGISTRY = {
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "text"),
    "fineweb": ("HuggingFaceFW/fineweb", "text"),
    "the-pile": ("monology/pile-uncopyrighted", "text"),
    "slimpajama": ("cerebras/SlimPajama-627B", "text"),
}


def write_meta(bin_path: Path, n_tokens: int, vocab_size: int, dtype: str = "uint32") -> None:
    """Write a .meta.json sidecar alongside a .bin file."""
    meta_path = bin_path.with_suffix(".meta.json")
    meta = {
        "dtype": dtype,
        "n_tokens": n_tokens,
        "vocab_size": vocab_size,
    }
    meta_path.write_text(json.dumps(meta, indent=2))


def prepare_dataset(
    dataset_name: str,
    output_dir: str | Path,
    n_tokens: int = 1_000_000_000,
    val_tokens: int = 5_000_000,
    tokenizer_name: str = "cl100k_base",
) -> None:
    """Stream a HuggingFace dataset, tokenize with tiktoken, and write .bin files."""
    from datasets import load_dataset

    if dataset_name not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Available: {', '.join(DATASET_REGISTRY.keys())}"
        )

    hf_path, text_field = DATASET_REGISTRY[dataset_name]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    enc = tiktoken.get_encoding(tokenizer_name)
    vocab_size = enc.n_vocab  # 100257 for cl100k_base

    total_needed = n_tokens + val_tokens
    print(f"Dataset: {dataset_name} ({hf_path})")
    print(f"Tokenizer: {tokenizer_name} (vocab_size={vocab_size})")
    print(f"Target: {n_tokens:,} train + {val_tokens:,} val = {total_needed:,} tokens")
    print(f"Output: {output_dir}")

    # Stream dataset and write tokens directly to disk (memory-efficient).
    # Uses a write buffer to avoid per-token disk writes.
    ds = load_dataset(hf_path, split="train", streaming=True)

    train_path = output_dir / "train.bin"
    val_path = output_dir / "val.bin"

    BUFFER_SIZE = 10_000_000  # Flush every 10M tokens (~40MB at uint32)

    token_count = 0
    buffer = []
    train_written = 0
    val_written = 0
    train_file = open(train_path, "wb")
    val_file = None  # Open when we reach val split

    pbar = tqdm(total=total_needed, unit="tok", desc="Tokenizing")

    for example in ds:
        text = example[text_field]
        if not text or not text.strip():
            continue
        ids = enc.encode_ordinary(text)
        buffer.extend(ids)
        token_count += len(ids)
        pbar.update(len(ids))

        # Flush buffer to disk when large enough
        if len(buffer) >= BUFFER_SIZE or token_count >= total_needed:
            arr = np.array(buffer, dtype=np.uint32)
            buffer = []

            # Split between train and val
            remaining_train = n_tokens - train_written
            if remaining_train > 0:
                train_chunk = arr[:remaining_train]
                train_chunk.tofile(train_file)
                train_written += len(train_chunk)
                arr = arr[remaining_train:]

            if len(arr) > 0 and val_written < val_tokens:
                if val_file is None:
                    val_file = open(val_path, "wb")
                remaining_val = val_tokens - val_written
                val_chunk = arr[:remaining_val]
                val_chunk.tofile(val_file)
                val_written += len(val_chunk)

        if token_count >= total_needed:
            break

    # Flush any remaining buffer
    if buffer:
        arr = np.array(buffer, dtype=np.uint32)
        remaining_train = n_tokens - train_written
        if remaining_train > 0:
            train_chunk = arr[:remaining_train]
            train_chunk.tofile(train_file)
            train_written += len(train_chunk)
            arr = arr[remaining_train:]
        if len(arr) > 0 and val_written < val_tokens:
            if val_file is None:
                val_file = open(val_path, "wb")
            remaining_val = val_tokens - val_written
            val_chunk = arr[:remaining_val]
            val_chunk.tofile(val_file)
            val_written += len(val_chunk)

    train_file.close()
    if val_file is not None:
        val_file.close()
    pbar.close()

    if train_written < n_tokens:
        print(f"Warning: only got {train_written:,} train tokens (needed {n_tokens:,})")
    if val_written < val_tokens:
        print(f"Warning: only got {val_written:,} val tokens (needed {val_tokens:,})")

    write_meta(train_path, train_written, vocab_size)
    print(f"Wrote {train_written:,} train tokens -> {train_path}")

    write_meta(val_path, val_written, vocab_size)
    print(f"Wrote {val_written:,} val tokens -> {val_path}")

    print("Done!")


def main():
    parser = argparse.ArgumentParser(
        description="Download and tokenize datasets for hybrid-lm training"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=list(DATASET_REGISTRY.keys()),
        help="Dataset to download and tokenize",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for .bin files",
    )
    parser.add_argument(
        "--n-tokens",
        type=int,
        default=1_000_000_000,
        help="Number of training tokens (default: 1B)",
    )
    parser.add_argument(
        "--val-tokens",
        type=int,
        default=5_000_000,
        help="Number of validation tokens (default: 5M)",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="cl100k_base",
        help="tiktoken encoding name (default: cl100k_base)",
    )
    args = parser.parse_args()

    prepare_dataset(
        dataset_name=args.dataset,
        output_dir=args.output_dir,
        n_tokens=args.n_tokens,
        val_tokens=args.val_tokens,
        tokenizer_name=args.tokenizer,
    )


if __name__ == "__main__":
    main()
