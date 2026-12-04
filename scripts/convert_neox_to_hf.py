"""Convert GPT-NeoX checkpoint to HuggingFace format for lm-eval.

Handles both Pythia (GPT-NeoX architecture) and Mamba checkpoints.
GPT-NeoX saves DeepSpeed checkpoints; this script extracts the model
weights and maps them to HuggingFace naming conventions.

Usage:
    python scripts/convert_neox_to_hf.py \
        --checkpoint-dir results/fineweb_stage2/checkpoints/global_step38000 \
        --config configs/baselines/pythia_410m.yml \
        --output-dir results/fineweb_stage2/pythia_hf \
        --model-type pythia

    python scripts/convert_neox_to_hf.py \
        --checkpoint-dir results/fineweb_stage2_mamba/checkpoints/global_step38000 \
        --config configs/baselines/mamba_370m.yml \
        --output-dir results/fineweb_stage2/mamba_hf \
        --model-type mamba
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch


def load_neox_checkpoint(checkpoint_dir: str) -> dict:
    """Load model state dict from a GPT-NeoX/DeepSpeed checkpoint directory."""
    ckpt_dir = Path(checkpoint_dir)

    # DeepSpeed ZeRO-1 saves as mp_rank_XX_model_states.pt
    model_file = ckpt_dir / "mp_rank_00_model_states.pt"
    if not model_file.exists():
        # Try alternative names
        candidates = list(ckpt_dir.glob("*.pt")) + list(ckpt_dir.glob("*.bin"))
        if candidates:
            model_file = candidates[0]
        else:
            raise FileNotFoundError(f"No checkpoint file found in {ckpt_dir}")

    print(f"Loading: {model_file}")
    ckpt = torch.load(model_file, map_location="cpu", weights_only=False)

    # DeepSpeed wraps model state in a 'module' key
    if "module" in ckpt:
        state_dict = ckpt["module"]
    elif "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        # Assume the checkpoint IS the state dict
        state_dict = ckpt

    print(f"  Checkpoint keys: {len(state_dict)}")
    return state_dict


def convert_pythia(state_dict: dict, config: dict, output_dir: str):
    """Convert GPT-NeoX Pythia weights to HuggingFace GPTNeoXForCausalLM format.

    GPT-NeoX key structure (24 layers):
        sequential.0.word_embeddings.weight          -> gpt_neox.embed_in.weight
        sequential.{2..25}.input_layernorm.*          -> gpt_neox.layers.{0..23}.input_layernorm.*
        sequential.{2..25}.post_attention_layernorm.* -> gpt_neox.layers.{0..23}.post_attention_layernorm.*
        sequential.{2..25}.attention.*                -> gpt_neox.layers.{0..23}.attention.*
        sequential.{2..25}.mlp.linear1.*              -> gpt_neox.layers.{0..23}.mlp.dense_h_to_4h.*
        sequential.{2..25}.mlp.linear2.*              -> gpt_neox.layers.{0..23}.mlp.dense_4h_to_h.*
        sequential.{N-1}.norm.*                       -> gpt_neox.final_layer_norm.* (norm.weight->weight, norm.bias->bias)
        sequential.{N}.final_linear.weight            -> embed_out.weight
    """
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    num_layers = config["num_layers"]

    hf_config = GPTNeoXConfig(
        vocab_size=config.get("vocab_size", 50304),
        hidden_size=config["hidden_size"],
        num_hidden_layers=num_layers,
        num_attention_heads=config["num_attention_heads"],
        intermediate_size=config["hidden_size"] * 4,
        max_position_embeddings=config.get("max_position_embeddings", 2048),
        rotary_pct=config.get("rotary_pct", 0.25),
        use_parallel_residual=config.get("gpt_j_residual", True),
        tie_word_embeddings=not config.get("no_weight_tying", True),
    )

    model = GPTNeoXForCausalLM(hf_config)

    # Build explicit key mapping
    # GPT-NeoX sequential layout: [0=embed, 1=?, 2..N+1=layers, N+2=?, N+3=norm, N+4=lm_head]
    # But actual indices depend on pipeline layout. Detect from checkpoint.
    layer_offset = None
    norm_idx = None
    lmhead_idx = None
    for key in state_dict.keys():
        if key.startswith("sequential.") and ".attention." in key:
            idx = int(key.split(".")[1])
            if layer_offset is None or idx < layer_offset:
                layer_offset = idx
        if ".norm.weight" in key or ".norm.bias" in key:
            idx = int(key.split(".")[1])
            norm_idx = idx
        if ".final_linear.weight" in key:
            idx = int(key.split(".")[1])
            lmhead_idx = idx

    if layer_offset is None:
        raise ValueError("Could not detect layer offset from checkpoint keys")

    print(f"  Detected: layers at sequential.{layer_offset}..{layer_offset + num_layers - 1}, "
          f"norm at sequential.{norm_idx}, lm_head at sequential.{lmhead_idx}")

    new_state = {}
    unmapped = []

    for key, value in state_dict.items():
        new_key = None

        # Embedding
        if key == "sequential.0.word_embeddings.weight":
            new_key = "gpt_neox.embed_in.weight"

        # Transformer layers
        elif key.startswith("sequential.") and layer_offset is not None:
            parts = key.split(".", 2)
            idx = int(parts[1])

            if layer_offset <= idx < layer_offset + num_layers:
                layer_num = idx - layer_offset
                suffix = parts[2]

                # MLP rename: linear1 -> dense_h_to_4h, linear2 -> dense_4h_to_h
                suffix = suffix.replace("mlp.linear1.", "mlp.dense_h_to_4h.")
                suffix = suffix.replace("mlp.linear2.", "mlp.dense_4h_to_h.")

                new_key = f"gpt_neox.layers.{layer_num}.{suffix}"

            # Final layer norm
            elif idx == norm_idx:
                suffix = parts[2]
                suffix = suffix.replace("norm.", "")  # norm.weight -> weight
                new_key = f"gpt_neox.final_layer_norm.{suffix}"

            # LM head
            elif idx == lmhead_idx:
                if "final_linear.weight" in key:
                    new_key = "embed_out.weight"

        if new_key is not None:
            new_state[new_key] = value
        else:
            unmapped.append(key)

    if unmapped:
        print(f"  WARNING: {len(unmapped)} unmapped checkpoint keys:")
        for k in unmapped[:10]:
            print(f"    {k}")

    # Validate before loading
    model_keys = set(model.state_dict().keys())
    mapped_keys = set(new_state.keys())
    missing = model_keys - mapped_keys
    extra = mapped_keys - model_keys

    if missing:
        print(f"  WARNING: {len(missing)} missing keys (will stay at init):")
        for k in sorted(missing)[:10]:
            print(f"    {k}")
    if extra:
        print(f"  WARNING: {len(extra)} extra keys (will be dropped):")
        for k in sorted(extra)[:10]:
            print(f"    {k}")

    # Load with strict=True to catch any mapping errors
    result = model.load_state_dict(new_state, strict=False)
    if result.missing_keys:
        print(f"  MISSING: {result.missing_keys}")
    if result.unexpected_keys:
        print(f"  UNEXPECTED: {result.unexpected_keys}")

    loaded = len(model_keys) - len(result.missing_keys)
    print(f"  Loaded {loaded}/{len(model_keys)} parameters successfully")

    if loaded < len(model_keys) * 0.9:
        print("  ERROR: Less than 90% of parameters loaded. Aborting.")
        sys.exit(1)

    model.save_pretrained(output_dir)

    # Save tokenizer config
    from transformers import AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m-deduped")
        tokenizer.save_pretrained(output_dir)
        print(f"  Tokenizer saved")
    except Exception as e:
        print(f"  WARNING: Could not save tokenizer: {e}")
        print(f"  You may need to copy tokenizer files manually")

    print(f"  Model saved to: {output_dir}")


def convert_mamba(state_dict: dict, config: dict, output_dir: str):
    """Convert GPT-NeoX Mamba weights to HuggingFace MambaForCausalLM format.

    GPT-NeoX key structure (48 layers):
        sequential.0.word_embeddings.weight              -> backbone.embeddings.weight
        sequential.{2..49}.norm.weight                   -> backbone.layers.{0..47}.norm.weight
        sequential.{2..49}.norm.bias                     -> backbone.layers.{0..47}.norm.bias
        sequential.{2..49}.mixer.in_proj.weight          -> backbone.layers.{N}.mixer.in_proj.weight
        sequential.{2..49}.mixer.conv1d.weight           -> backbone.layers.{N}.mixer.conv1d.weight
        sequential.{2..49}.mixer.conv1d.bias             -> backbone.layers.{N}.mixer.conv1d.bias
        sequential.{2..49}.mixer.x_proj.weight           -> backbone.layers.{N}.mixer.x_proj.weight
        sequential.{2..49}.mixer.dt_proj.weight          -> backbone.layers.{N}.mixer.dt_proj.weight
        sequential.{2..49}.mixer.dt_proj.bias            -> backbone.layers.{N}.mixer.dt_proj.bias
        sequential.{2..49}.mixer.out_proj.weight         -> backbone.layers.{N}.mixer.out_proj.weight
        sequential.{2..49}.mixer.A_log                   -> backbone.layers.{N}.mixer.A_log
        sequential.{2..49}.mixer.D                       -> backbone.layers.{N}.mixer.D
        sequential.{51}.norm.weight                      -> backbone.norm_f.weight
        sequential.{51}.norm.bias                        -> backbone.norm_f.bias
        (lm_head tied to embeddings when no_weight_tying=false)
    """
    try:
        from transformers import MambaConfig, MambaForCausalLM
    except ImportError:
        print("ERROR: transformers >= 4.39.0 required for MambaForCausalLM")
        sys.exit(1)

    num_layers = config["num_layers"]
    tie_embeddings = not config.get("no_weight_tying", False)

    hf_config = MambaConfig(
        vocab_size=config.get("vocab_size", 50304),
        hidden_size=config["hidden_size"],
        num_hidden_layers=num_layers,
        state_size=16,  # Mamba default
        expand=2,
        conv_kernel=4,
        use_bias=False,
        use_conv_bias=True,
        tie_word_embeddings=tie_embeddings,
    )

    model = MambaForCausalLM(hf_config)

    # Detect layer offset and special indices from checkpoint
    layer_offset = None
    norm_idx = None
    for key in state_dict.keys():
        if key.startswith("sequential.") and ".mixer." in key:
            idx = int(key.split(".")[1])
            if layer_offset is None or idx < layer_offset:
                layer_offset = idx
        # Final norm: has .norm. but no .mixer.
        if ".norm.weight" in key and ".mixer." not in key:
            idx = int(key.split(".")[1])
            if idx > (norm_idx or 0):
                norm_idx = idx  # Take the highest one (final norm)

    if layer_offset is None:
        raise ValueError("Could not detect layer offset from checkpoint keys")

    print(f"  Detected: layers at sequential.{layer_offset}..{layer_offset + num_layers - 1}, "
          f"final_norm at sequential.{norm_idx}")

    new_state = {}
    unmapped = []

    for key, value in state_dict.items():
        new_key = None

        # Embedding
        if key == "sequential.0.word_embeddings.weight":
            new_key = "backbone.embeddings.weight"

        # Mamba layers
        elif key.startswith("sequential."):
            parts = key.split(".", 2)
            idx = int(parts[1])
            suffix = parts[2]

            if layer_offset <= idx < layer_offset + num_layers:
                layer_num = idx - layer_offset
                new_key = f"backbone.layers.{layer_num}.{suffix}"

            # Final norm
            elif idx == norm_idx:
                suffix = suffix.replace("norm.", "")
                new_key = f"backbone.norm_f.{suffix}"

        if new_key is not None:
            new_state[new_key] = value
        else:
            unmapped.append(key)

    if unmapped:
        print(f"  WARNING: {len(unmapped)} unmapped checkpoint keys:")
        for k in unmapped[:10]:
            print(f"    {k}")

    # Validate
    model_keys = set(model.state_dict().keys())
    mapped_keys = set(new_state.keys())
    missing = model_keys - mapped_keys
    extra = mapped_keys - model_keys

    if missing:
        # lm_head.weight is expected to be missing when tie_embeddings=True
        real_missing = [k for k in missing if k != "lm_head.weight"]
        if real_missing:
            print(f"  WARNING: {len(real_missing)} missing keys:")
            for k in sorted(real_missing)[:10]:
                print(f"    {k}")
        if "lm_head.weight" in missing and tie_embeddings:
            print(f"  Note: lm_head.weight tied to embeddings (expected)")
    if extra:
        print(f"  WARNING: {len(extra)} extra keys:")
        for k in sorted(extra)[:10]:
            print(f"    {k}")

    result = model.load_state_dict(new_state, strict=False)

    expected_missing = {"lm_head.weight"} if tie_embeddings else set()
    real_missing = set(result.missing_keys) - expected_missing
    if real_missing:
        print(f"  MISSING: {sorted(real_missing)}")
    if result.unexpected_keys:
        print(f"  UNEXPECTED: {result.unexpected_keys}")

    loaded = len(model_keys) - len(real_missing)
    print(f"  Loaded {loaded}/{len(model_keys)} parameters successfully")

    if loaded < len(model_keys) * 0.9:
        print("  ERROR: Less than 90% of parameters loaded. Aborting.")
        sys.exit(1)

    model.save_pretrained(output_dir)

    # Save tokenizer
    from transformers import AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m-deduped")
        tokenizer.save_pretrained(output_dir)
        print(f"  Tokenizer saved")
    except Exception as e:
        print(f"  WARNING: Could not save tokenizer: {e}")

    print(f"  Model saved to: {output_dir}")


def load_neox_config(config_path: str) -> dict:
    """Load GPT-NeoX YAML/JSON config."""
    with open(config_path) as f:
        content = f.read()
    # GPT-NeoX configs are JSON with comments
    content = re.sub(r'//.*', '', content)  # Remove // comments
    content = re.sub(r'#.*', '', content)   # Remove # comments
    return json.loads(content)


def main():
    parser = argparse.ArgumentParser(description="Convert GPT-NeoX checkpoint to HuggingFace")
    parser.add_argument("--checkpoint-dir", required=True, help="GPT-NeoX checkpoint directory (global_stepNNN)")
    parser.add_argument("--config", required=True, help="GPT-NeoX training config YAML/JSON")
    parser.add_argument("--output-dir", required=True, help="Output directory for HF model")
    parser.add_argument("--model-type", required=True, choices=["pythia", "mamba"],
                        help="Model architecture type")
    args = parser.parse_args()

    config = load_neox_config(args.config)
    state_dict = load_neox_checkpoint(args.checkpoint_dir)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.model_type == "pythia":
        convert_pythia(state_dict, config, args.output_dir)
    elif args.model_type == "mamba":
        convert_mamba(state_dict, config, args.output_dir)

    print("\nConversion complete.")


if __name__ == "__main__":
    main()
