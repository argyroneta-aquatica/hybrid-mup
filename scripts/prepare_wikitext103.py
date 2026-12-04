"""Download and tokenize WikiText-103 for training.

Downloads via HuggingFace datasets (wikitext-103-raw-v1).

Usage:
    python scripts/prepare_wikitext103.py
    python scripts/prepare_wikitext103.py --output-dir data/wikitext103 --tokenizer tiktoken
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

# HuggingFace split names → our output names
SPLIT_MAP = {
    "train": "train",
    "validation": "val",
    "test": "test",
}


def _ensure_tiktoken_cache(output_dir: Path) -> None:
    """Set TIKTOKEN_CACHE_DIR if not already set, so tiktoken can
    download BPE data even inside read-only containers."""
    if "TIKTOKEN_CACHE_DIR" not in os.environ:
        tiktoken_cache = output_dir / ".tiktoken_cache"
        tiktoken_cache.mkdir(parents=True, exist_ok=True)
        os.environ["TIKTOKEN_CACHE_DIR"] = str(tiktoken_cache)
        print(f"Set TIKTOKEN_CACHE_DIR={tiktoken_cache}")


def download_wikitext103() -> dict[str, list[str]]:
    """Download WikiText-103-raw via HuggingFace datasets.

    Cache location is controlled by HF_HOME / HF_DATASETS_CACHE env vars.
    Returns a dict mapping our split names to lists of text lines.
    """
    from datasets import load_dataset

    hf_cache = os.environ.get("HF_DATASETS_CACHE") or os.environ.get("HF_HOME") or "~/.cache/huggingface"
    print(f"Downloading WikiText-103 via HuggingFace datasets (cache: {hf_cache})...")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1")

    splits = {}
    for hf_split, our_name in SPLIT_MAP.items():
        texts = [row["text"] for row in ds[hf_split] if row["text"].strip()]
        splits[our_name] = texts
        print(f"  {our_name}: {len(texts):,} non-empty lines")

    return splits


def main():
    parser = argparse.ArgumentParser(description="Prepare WikiText-103 dataset")
    parser.add_argument(
        "--output-dir", type=str, default="data/wikitext103",
        help="Output directory for tokenized .bin files",
    )
    parser.add_argument(
        "--tokenizer", type=str, default="tiktoken",
        choices=["tiktoken", "sentencepiece"],
        help="Tokenizer to use (default: tiktoken)",
    )
    parser.add_argument(
        "--tokenizer-path", type=str, default=None,
        help="Path to sentencepiece model (required if tokenizer=sentencepiece)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Ensure tiktoken can cache BPE data (needed in containers) ---
    _ensure_tiktoken_cache(output_dir)

    # --- Download (cache location controlled by HF_HOME / HF_DATASETS_CACHE env vars) ---
    splits = download_wikitext103()

    # --- Tokenize ---
    from data.tokenizer import Tokenizer

    tok = Tokenizer(args.tokenizer, args.tokenizer_path)
    print(f"Tokenizer: {args.tokenizer} (vocab_size={tok.vocab_size})")

    max_id = 0
    for split_name, lines in splits.items():
        print(f"\nProcessing {split_name}...")

        full_text = "\n".join(lines)
        print(f"  Text length: {len(full_text):,} chars")

        # Tokenize
        token_ids = tok.encode(full_text)
        n_tokens = len(token_ids)
        split_max_id = max(token_ids) if token_ids else 0
        max_id = max(max_id, split_max_id)
        dtype = np.uint32 if split_max_id >= 65536 else np.uint16
        print(f"  Tokens: {n_tokens:,} (max_id={split_max_id}, dtype={dtype.__name__})")

        # Save
        out_path = output_dir / f"{split_name}.bin"
        np.array(token_ids, dtype=dtype).tofile(str(out_path))
        file_size_mb = out_path.stat().st_size / 1e6
        print(f"  Saved: {out_path} ({file_size_mb:.1f} MB)")

    # --- Print summary for config ---
    train_path = output_dir / "train.bin"
    train_size = train_path.stat().st_size
    sample_dtype = np.uint32 if max_id >= 65536 else np.uint16
    n_train_tokens = train_size // np.dtype(sample_dtype).itemsize

    batch_size = 32
    seq_len = 2048
    tokens_per_step = batch_size * seq_len
    steps_per_epoch = n_train_tokens // tokens_per_step

    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Vocab size:       {tok.vocab_size}")
    print(f"  Train tokens:     {n_train_tokens:,}")
    print(f"  Tokens per step:  {tokens_per_step:,} (batch_size={batch_size}, seq_len={seq_len})")
    print(f"  Steps per epoch:  {steps_per_epoch:,}")
    print(f"  5 epochs:         {5 * steps_per_epoch:,} steps")
    print(f"  10 epochs:        {10 * steps_per_epoch:,} steps")
    print(f"{'='*60}")
    print(f"\nUpdate your config with:")
    print(f"  vocab_size: {tok.vocab_size}")
    print(f"  dataset_path: \"{args.output_dir}\"")
    print(f"  max_steps: {5 * steps_per_epoch}  # for 5 epochs")


if __name__ == "__main__":
    main()
