"""Download and tokenize WikiText-2 for Phase 1b training stability experiments.

Downloads WikiText-2-raw via HuggingFace datasets (wikitext-2-raw-v1).
Tokenizes with GPT-2 BPE tokenizer (tiktoken 'gpt2' encoding, vocab_size=50257).
Output: data/wikitext2/{train,val,test}.bin as uint16 (all GPT-2 token IDs < 65536).

Usage:
    python scripts/prepare_wikitext2.py
    python scripts/prepare_wikitext2.py --output-dir data/wikitext2
"""

from __future__ import annotations

import argparse
import json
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


def download_wikitext2() -> dict[str, list[str]]:
    """Download WikiText-2-raw via HuggingFace datasets.

    Cache location is controlled by HF_HOME / HF_DATASETS_CACHE env vars.
    Returns a dict mapping our split names to lists of text lines.
    """
    from datasets import load_dataset

    hf_cache = os.environ.get("HF_DATASETS_CACHE") or os.environ.get("HF_HOME") or "~/.cache/huggingface"
    print(f"Downloading WikiText-2 via HuggingFace datasets (cache: {hf_cache})...")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1")

    splits = {}
    for hf_split, our_name in SPLIT_MAP.items():
        texts = [row["text"] for row in ds[hf_split] if row["text"].strip()]
        splits[our_name] = texts
        print(f"  {our_name}: {len(texts):,} non-empty lines")

    return splits


def main():
    parser = argparse.ArgumentParser(description="Prepare WikiText-2 dataset")
    parser.add_argument(
        "--output-dir", type=str, default="data/wikitext2",
        help="Output directory for tokenized .bin files",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Ensure tiktoken can cache BPE data (needed in containers) ---
    _ensure_tiktoken_cache(output_dir)

    # --- Download (cache location controlled by HF_HOME / HF_DATASETS_CACHE env vars) ---
    splits = download_wikitext2()

    # --- Tokenize with GPT-2 BPE (tiktoken 'gpt2' encoding) ---
    from data.tokenizer import Tokenizer

    tok = Tokenizer("tiktoken", encoding="gpt2")
    print(f"Tokenizer: tiktoken gpt2 (vocab_size={tok.vocab_size})")

    for split_name, lines in splits.items():
        print(f"\nProcessing {split_name}...")

        full_text = "\n".join(lines)
        print(f"  Text length: {len(full_text):,} chars")

        # Tokenize
        token_ids = tok.encode(full_text)
        n_tokens = len(token_ids)
        max_id = max(token_ids) if token_ids else 0
        print(f"  Tokens: {n_tokens:,} (max_id={max_id})")

        # GPT-2 vocab is 50257 — all IDs fit in uint16
        assert max_id < 65536, f"Token ID {max_id} exceeds uint16 range"

        out_path = output_dir / f"{split_name}.bin"
        np.array(token_ids, dtype=np.uint16).tofile(str(out_path))
        file_size_mb = out_path.stat().st_size / 1e6
        print(f"  Saved: {out_path} ({file_size_mb:.1f} MB)")

    # --- Write meta.json so detect_data_format() returns the right values ---
    # without relying on the uint32-max heuristic, which mis-identifies
    # uint16 data as uint32 and produces vocab=100277 instead of 50257.
    meta = {
        "dtype": "uint16",
        "vocab_size": tok.vocab_size,
        "tokenizer": "gpt2",
        "tokenizer_source": "tiktoken",
    }
    meta_path = output_dir / "meta.json"
    with open(meta_path, "w") as fp:
        json.dump(meta, fp, indent=2)
    print(f"  Saved: {meta_path}")

    # --- Summary ---
    train_path = output_dir / "train.bin"
    n_train_tokens = train_path.stat().st_size // 2  # uint16 = 2 bytes

    seq_len = 128
    batch_size = 64
    tokens_per_step = batch_size * seq_len
    steps_per_epoch = n_train_tokens // tokens_per_step

    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Vocab size:       {tok.vocab_size}")
    print(f"  Train tokens:     {n_train_tokens:,}")
    print(f"  Tokens per step:  {tokens_per_step:,} (batch_size={batch_size}, seq_len={seq_len})")
    print(f"  Steps per epoch:  {steps_per_epoch:,}")
    print(f"  Phase 1b uses 1000 steps ({1000 / max(1, steps_per_epoch):.1f} epochs)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
