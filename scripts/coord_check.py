"""Coordinate check: verify μP activation width-independence.

Standard μP validation (Yang et al. 2022): train for 10 steps at
multiple widths and verify that mean absolute activation per layer
remains independent of width. Under correct μP, lines should overlap.
Under SP, they diverge proportionally to width.

Usage:
    .venv/bin/python scripts/coord_check.py --arch HHHH --scheme mup_naive --data-dir data/wikitext103
    .venv/bin/python scripts/coord_check.py --arch MHMH --scheme sp --data-dir data/wikitext103
    .venv/bin/python scripts/coord_check.py --arch HHHH --scheme mup_naive --widths 128 256 512 1024 2048
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections import OrderedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model.hybrid_lm import HybridLM
from data.collator import TokenCollator
from data.dataset import TokenDataset
from parameterization.config_builder import (
    build_phase2a_model_config,
    build_phase2b_model_config,
    build_gla_hybrid_config,
    PHASE2A_ARCHS,
    PHASE2B_ARCHS,
)
from parameterization.schemes import apply_parameterization, build_param_groups
from training.scheduler import CosineWarmupScheduler
from utils.seed import set_seed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEPTH = 16
N_STEPS = 10
N_SEEDS = 5
LR = 1.0


def detect_data_format(data_dir: Path) -> tuple[str, int]:
    for meta_name in ("meta.json", "train.meta.json"):
        meta_path = data_dir / meta_name
        if meta_path.exists():
            import json as _json
            meta = _json.load(open(meta_path))
            return meta.get("dtype", "uint16"), meta.get("vocab_size", 50257)
    train_path = data_dir / "train.bin"
    sample = np.fromfile(str(train_path), dtype=np.uint32, count=100000)
    max_id = int(sample.max())
    if max_id >= 65536:
        full_data = np.fromfile(str(train_path), dtype=np.uint32)
        max_id = int(full_data.max())
        return "uint32", 100277 if max_id < 100277 else max_id + 1
    return "uint16", 50257


def build_model(arch, width, scheme, vocab_size, device):
    use_split = scheme in ("mup_blockwise", "mup_blockwise_faithful")
    if arch in PHASE2A_ARCHS:
        config = build_phase2a_model_config(
            arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
            depth_scaling=False, ssm_split_projections=use_split,
        )
    elif arch in PHASE2B_ARCHS:
        config = build_phase2b_model_config(
            arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
            depth_scaling=False, hybrid_mode="parallel", hybrid_merge="add",
            ssm_split_projections=use_split,
        )
    elif arch in ("GTGT", "GT", "GLA"):  # Gated Linear Attention hybrid
        config = build_gla_hybrid_config(
            depth=DEPTH, width=width, vocab_size=vocab_size, depth_scaling=False,
        )
    else:
        raise ValueError(f"Unknown arch '{arch}'")
    model = HybridLM(config).to(device)
    apply_parameterization(model, scheme, config)
    return model, config


class CoordCheckRecorder:
    """Record mean absolute activation at every layer for coord check."""

    def __init__(self, model: HybridLM):
        self.model = model
        self._hooks = []
        self.records = {}  # step -> {layer_name: mean_abs_value}

    def install(self):
        # Embedding
        self._hooks.append(
            self.model.token_embed.register_forward_hook(
                lambda m, i, o: self._record("embed", o)))
        # Each block
        for idx, block in enumerate(self.model.blocks):
            name = f"block_{idx}"
            self._hooks.append(
                block.register_forward_hook(
                    self._make_hook(name)))
        # LM head
        self._hooks.append(
            self.model.lm_head.register_forward_hook(
                lambda m, i, o: self._record("logits", o)))

    def _make_hook(self, name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                self._record(name, output[0])
            else:
                self._record(name, output)
        return hook

    def _record(self, name, tensor):
        if not hasattr(self, "_current_step"):
            self._current_step = 0
        step = self._current_step
        if step not in self.records:
            self.records[step] = {}
        self.records[step][name] = tensor.detach().float().abs().mean().item()

    def set_step(self, step):
        self._current_step = step

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def run_coord_check(arch, width, scheme, seed, data_dir, device):
    """Run coord check for a single (arch, width, scheme, seed)."""
    set_seed(seed)
    dtype, vocab_size = detect_data_format(data_dir)

    model, config = build_model(arch, width, scheme, vocab_size, device)
    model.train()

    param_groups = build_param_groups(model, scheme, LR, config)
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    train_path = data_dir / "train.bin"
    dataset = TokenDataset(train_path, seq_len=128, dtype=dtype)
    loader = DataLoader(dataset, batch_size=16, shuffle=True,
                        collate_fn=TokenCollator(), drop_last=True)

    recorder = CoordCheckRecorder(model)
    recorder.install()

    data_iter = iter(loader)

    for step in range(N_STEPS + 1):
        recorder.set_step(step)

        batch = next(data_iter)
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)

        result = model(input_ids, targets=targets)

        if step < N_STEPS:
            loss = result["loss"]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    recorder.remove()
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return recorder.records


def plot_coord_check(all_results, arch, scheme, widths, output_dir):
    """Plot coord check: mean abs activation vs step, one line per width."""
    # Get layer names from first result
    sample = list(all_results.values())[0]
    layer_names = list(sample[0].keys())

    # Group: embed, blocks (sample a few), logits
    key_layers = ["embed"]
    block_indices = [0, len([l for l in layer_names if l.startswith("block_")]) // 2,
                     len([l for l in layer_names if l.startswith("block_")]) - 1]
    for idx in block_indices:
        key_layers.append(f"block_{idx}")
    key_layers.append("logits")

    n_layers = len(key_layers)
    fig, axes = plt.subplots(1, n_layers, figsize=(4 * n_layers, 4))
    fig.suptitle(f"Coord Check: {arch} / {scheme} (depth={DEPTH}, lr={LR})",
                 fontsize=14, y=1.02)

    width_colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(widths)))

    for i, layer in enumerate(key_layers):
        ax = axes[i]
        for j, w in enumerate(widths):
            # Average across seeds
            steps_data = {}
            for seed in range(N_SEEDS):
                key = (w, seed)
                if key not in all_results:
                    continue
                records = all_results[key]
                for step, layer_vals in records.items():
                    if layer in layer_vals:
                        if step not in steps_data:
                            steps_data[step] = []
                        steps_data[step].append(layer_vals[layer])

            if not steps_data:
                continue

            steps = sorted(steps_data.keys())
            means = [np.mean(steps_data[s]) for s in steps]
            stds = [np.std(steps_data[s]) for s in steps]

            ax.plot(steps, means, "o-", color=width_colors[j], label=f"w={w}",
                    linewidth=1.5, markersize=4)
            ax.fill_between(steps,
                            [m - s for m, s in zip(means, stds)],
                            [m + s for m, s in zip(means, stds)],
                            color=width_colors[j], alpha=0.15)

        ax.set_title(layer, fontsize=11)
        ax.set_xlabel("Step")
        if i == 0:
            ax.set_ylabel("Mean |activation|")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fname = f"coord_check_{arch}_{scheme}.png"
    fig.savefig(output_dir / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")


def main():
    global N_SEEDS, LR
    parser = argparse.ArgumentParser(description="Coordinate check for μP validation")
    parser.add_argument("--arch", type=str, required=True)
    # `mup_flat` added 2026-08-13: it is the scheme that BREAKS transfer (12.51%
    # gap), so it is the only cell where the coordinate check could be seen
    # PASSING while transfer FAILS. Every coord-check run on disk shows the other
    # direction. `apply_parameterization` and `build_param_groups` already support it.
    parser.add_argument("--scheme", type=str, required=True,
                        choices=["sp", "mup_naive", "mup_flat", "mup_blockwise",
                                 "mup_blockwise_faithful"])
    parser.add_argument("--widths", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds (default: 5)")
    parser.add_argument("--data-dir", type=str, default="data/wikitext103")
    parser.add_argument("--output-dir", type=str, default="results/plots/coord_check")
    # `LR` was a module constant at 1.0, which is muP's own claim -- eta = 1 is meant to work
    # at every width -- and is therefore right for mup_naive. It is NOT right for a scheme
    # without that property: mup_flat's argmin was measured at 0.003 (w256, w512)
    # and 0.001 (w1024), with eta in {1, 3, 10, 30} DIVERGENT at every width. Running
    # the check at 1.0 there measures divergence rather than the parameterization, so the
    # learning rate has to be settable to compare schemes at their own operating points.
    parser.add_argument("--lr", type=float, default=LR,
                        help=f"base learning rate (default {LR}, muP's eta=1 claim)")
    args = parser.parse_args()

    N_SEEDS = args.seeds
    LR = args.lr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Coord Check: {args.arch} / {args.scheme}")
    print(f"  Widths: {args.widths}")
    print(f"  Seeds: {N_SEEDS}, Steps: {N_STEPS}, LR: {LR}")
    print(f"  Device: {device}")

    all_results = {}
    all_json = {}

    for w in args.widths:
        for seed in range(N_SEEDS):
            print(f"\n  w={w}, seed={seed}...")
            records = run_coord_check(
                args.arch, w, args.scheme, seed, data_dir, device)
            all_results[(w, seed)] = records

            # Store for JSON
            for step, layer_vals in records.items():
                for layer, val in layer_vals.items():
                    key = f"w{w}_seed{seed}_step{step}_{layer}"
                    all_json[key] = val

    print("\nGenerating plot...")
    plot_coord_check(all_results, args.arch, args.scheme, args.widths, output_dir)

    # Save raw data
    json_path = output_dir / f"coord_check_{args.arch}_{args.scheme}.json"
    with open(json_path, "w") as f:
        json.dump(all_json, f, indent=2)
    print(f"  Raw data: {json_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
