"""Retokenize FineWeb-Edu with GPT-NeoX tokenizer (Pythia/Mamba vocab).

Produces .bin files compatible with all three models:
- Pythia-410M (GPTNeoX, vocab=50304)
- Mamba-370M (same tokenizer)
- Our MHMH (same tokenizer for fair comparison)

Usage:
    # 5B tokens (same as Stage 2)
    python scripts/fineweb/prepare_data_neox.py \
        --n-tokens 5000000000 \
        --output-dir data/fineweb-edu-neox-5B

    # Quick test
    python scripts/fineweb/prepare_data_neox.py \
        --n-tokens 10000000 \
        --output-dir data/fineweb-edu-neox-test

Prerequisites:
    pip install transformers datasets
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Tokenize FineWeb-Edu with GPT-NeoX tokenizer")
    parser.add_argument("--n-tokens", type=int, default=5_000_000_000,
                        help="Number of tokens to produce (default: 5B)")
    parser.add_argument("--val-tokens", type=int, default=10_000_000,
                        help="Validation tokens (default: 10M)")
    parser.add_argument("--output-dir", type=str, default="data/fineweb-edu-neox-5B")
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu",
                        help="HuggingFace dataset name")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--buffer-size", type=int, default=10_000_000,
                        help="Write buffer size in tokens (default: 10M)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load GPT-NeoX tokenizer (same as Pythia/Mamba)
    print("Loading GPT-NeoX tokenizer (EleutherAI/pythia-410m-deduped)...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m-deduped")
    vocab_size = 50304  # Padded vocab (matches Pythia model config)
    eos_id = tokenizer.eos_token_id

    print(f"  Tokenizer: {type(tokenizer).__name__}")
    print(f"  Vocab: {tokenizer.vocab_size} (model uses {vocab_size})")
    print(f"  EOS: {eos_id}")

    # Stream dataset
    print(f"\nStreaming: {args.dataset} ({args.split})")
    from datasets import load_dataset
    ds = load_dataset(args.dataset, split=args.split, streaming=True)

    total_target = args.n_tokens + args.val_tokens
    dtype = np.uint16  # vocab 50304 fits in uint16 (max 65535)

    # Tokenize and write in chunks
    for split_name, target_tokens, out_path in [
        ("train", args.n_tokens, output_dir / "train.bin"),
        ("val", args.val_tokens, output_dir / "val.bin"),
    ]:
        print(f"\n{'='*60}")
        print(f"Tokenizing {split_name}: {target_tokens:,} tokens -> {out_path}")
        print(f"{'='*60}")

        buffer = []
        total_written = 0
        n_docs = 0
        start = time.time()

        with open(out_path, "wb") as f:
            for example in ds:
                text = example.get("text", "")
                if not text.strip():
                    continue

                ids = tokenizer.encode(text)
                ids.append(eos_id)
                buffer.extend(ids)
                n_docs += 1

                # Flush buffer
                if len(buffer) >= args.buffer_size:
                    arr = np.array(buffer[:args.buffer_size], dtype=dtype)
                    arr.tofile(f)
                    total_written += len(arr)
                    buffer = buffer[args.buffer_size:]

                    elapsed = time.time() - start
                    rate = total_written / elapsed if elapsed > 0 else 0
                    pct = total_written / target_tokens * 100
                    print(f"  {total_written/1e6:.1f}M tokens ({pct:.1f}%), "
                          f"{n_docs:,} docs, {rate/1e6:.1f}M tok/s", end="\r")

                if total_written + len(buffer) >= target_tokens:
                    # Write remaining up to target
                    remaining = target_tokens - total_written
                    if remaining > 0 and buffer:
                        arr = np.array(buffer[:remaining], dtype=dtype)
                        arr.tofile(f)
                        total_written += len(arr)
                    break

        elapsed = time.time() - start
        print(f"\n  Done: {total_written:,} tokens, {n_docs:,} docs, {elapsed:.0f}s")

        # Save metadata
        meta = {
            "dtype": "uint16",
            "n_tokens": total_written,
            "vocab_size": vocab_size,
            "tokenizer": "EleutherAI/pythia-410m-deduped",
            "tokenizer_type": "GPTNeoX",
        }
        meta_path = output_dir / f"{split_name}.meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  Metadata: {meta_path}")

    print(f"\nAll done. Output: {output_dir}")
    print(f"  train.bin: {args.n_tokens:,} tokens")
    print(f"  val.bin:   {args.val_tokens:,} tokens")
    print(f"  dtype: uint16 (vocab {vocab_size} fits)")


if __name__ == "__main__":
    main()
