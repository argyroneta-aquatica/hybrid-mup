"""Convert flat .bin token files to Megatron MMapIndexedDataset format.

Our data: contiguous uint16 tokens with EOS (token_id=0) as document delimiters.
Megatron needs: .bin (raw tokens) + .idx (header + document boundaries).

Usage:
    python scripts/baselines/convert_to_megatron.py \
        --input data/fineweb-edu-neox-5B/train.bin \
        --output data/fineweb-edu-neox-5B/megatron/fineweb_text_document \
        --dtype uint16

    # This creates:
    #   fineweb_text_document.bin  (raw tokens, same as input but with Megatron header)
    #   fineweb_text_document.idx  (index file with document boundaries)
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import time

import numpy as np


# Megatron MMapIndexedDataset constants
# From: https://github.com/EleutherAI/gpt-neox/blob/main/megatron/data/indexed_dataset.py
MAGIC = b"MMIDIDX\x00\x00"
VERSION = 1

# dtype code mapping
DTYPE_CODES = {
    np.uint8: 1,
    np.int8: 2,
    np.int16: 3,
    np.int32: 4,
    np.int64: 5,
    np.float32: 6,  # originally "float" in Megatron, maps to float64
    np.float64: 7,
    np.uint16: 8,
}


def write_idx(output_prefix: str, sizes: list[int], doc_indices: list[int],
              dtype: np.dtype):
    """Write the .idx file for MMapIndexedDataset.

    Format:
        - 9 bytes: magic (MMIDIDX\x00\x00)
        - 8 bytes: version (uint64, little-endian)
        - 1 byte:  dtype code
        - 8 bytes: number of sequences (uint64)
        - 8 bytes: number of documents (uint64)
        - sizes array: int32[num_sequences] — length of each sequence
        - pointers array: int64[num_sequences] — byte offset of each sequence in .bin
        - doc_indices array: int64[num_documents+1] — document-to-sequence mapping (with sentinel)
    """
    idx_path = output_prefix + ".idx"
    num_sequences = len(sizes)
    num_documents = len(doc_indices) - 1  # doc_indices has sentinel at end
    dtype_code = DTYPE_CODES[dtype.type]

    # Compute byte pointers from sizes
    element_size = dtype.itemsize
    pointers = np.zeros(num_sequences, dtype=np.int64)
    offset = 0
    for i, size in enumerate(sizes):
        pointers[i] = offset
        offset += size * element_size

    with open(idx_path, "wb") as f:
        # Header
        f.write(MAGIC)
        f.write(struct.pack("<Q", VERSION))
        f.write(struct.pack("<B", dtype_code))
        f.write(struct.pack("<Q", num_sequences))
        f.write(struct.pack("<Q", num_documents))

        # Sizes
        np.array(sizes, dtype=np.int32).tofile(f)

        # Pointers
        pointers.tofile(f)

        # Document indices
        np.array(doc_indices, dtype=np.int64).tofile(f)

    print(f"  Written: {idx_path}")
    print(f"    Sequences: {num_sequences:,}")
    print(f"    Documents: {num_documents:,}")


def convert(input_path: str, output_prefix: str, dtype_str: str, eos_id: int):
    """Convert flat .bin to Megatron indexed format."""
    np_dtype = np.uint16 if dtype_str == "uint16" else np.uint32

    print(f"Loading: {input_path}")
    data = np.memmap(input_path, dtype=np_dtype, mode="r")
    total_tokens = len(data)
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  EOS token ID: {eos_id}")

    # Find document boundaries (EOS tokens)
    print("Finding document boundaries...")
    t0 = time.time()
    eos_positions = np.where(data == eos_id)[0]
    print(f"  Found {len(eos_positions):,} EOS tokens in {time.time()-t0:.1f}s")

    # Build sequences and document indices
    # Each document = tokens from after previous EOS to current EOS (inclusive)
    # doc_indices: length num_docs + 1 (sentinel at end = total num sequences)
    # doc_indices[d] = index of first sequence belonging to document d
    print("Building sequences...")
    sizes = []        # length of each sequence (= each document)
    doc_indices = [0]  # start with 0; sentinel added at end

    prev_end = 0
    for i, eos_pos in enumerate(eos_positions):
        doc_len = int(eos_pos - prev_end + 1)  # include EOS
        if doc_len > 0:
            sizes.append(doc_len)
            doc_indices.append(len(sizes))  # points past last seq of this doc
        prev_end = eos_pos + 1

        if (i + 1) % 1_000_000 == 0:
            print(f"  Processed {i+1:,}/{len(eos_positions):,} documents...", end="\r")

    # Handle trailing tokens after last EOS
    if prev_end < total_tokens:
        remaining = total_tokens - prev_end
        sizes.append(int(remaining))
        doc_indices.append(len(sizes))

    num_docs = len(doc_indices) - 1  # exclude sentinel
    print(f"\n  Documents: {num_docs:,}")
    print(f"  Total tokens in sequences: {sum(sizes):,}")

    # Write .bin (just copy the raw data — Megatron .bin is the same raw format)
    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)
    bin_path = output_prefix + ".bin"

    print(f"Writing: {bin_path}")
    # For large files, copy in chunks
    CHUNK = 100_000_000  # 100M tokens at a time
    with open(bin_path, "wb") as f:
        for start in range(0, total_tokens, CHUNK):
            end = min(start + CHUNK, total_tokens)
            chunk = np.array(data[start:end])  # read from memmap
            chunk.tofile(f)
            print(f"  Written {end:,}/{total_tokens:,} tokens...", end="\r")
    print(f"\n  Written: {bin_path} ({os.path.getsize(bin_path):,} bytes)")

    # Write .idx
    write_idx(output_prefix, sizes, doc_indices, np.dtype(np_dtype))

    print(f"\nDone. Output: {output_prefix}.{{bin,idx}}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert flat .bin to Megatron MMapIndexedDataset format")
    parser.add_argument("--input", required=True, help="Input .bin file (flat uint16/uint32)")
    parser.add_argument("--output", required=True,
                        help="Output prefix (creates .bin and .idx)")
    parser.add_argument("--dtype", default="uint16", choices=["uint16", "uint32"])
    parser.add_argument("--eos-id", type=int, default=0,
                        help="EOS token ID for document boundary detection (default: 0)")
    args = parser.parse_args()

    convert(args.input, args.output, args.dtype, args.eos_id)


if __name__ == "__main__":
    main()
