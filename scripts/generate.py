"""Interactive text generation from a checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from data.tokenizer import Tokenizer
from evaluation.generate import generate
from model.config import ModelConfig, TrainConfig
from model.hybrid_lm import HybridLM
from utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Generate text from hybrid LM")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt (interactive if omitted)")
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=None)
    args = parser.parse_args()

    model_config = ModelConfig.from_yaml(args.config)
    train_config = TrainConfig.from_yaml(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = HybridLM(model_config)
    load_checkpoint(args.checkpoint, model, device=device)
    model = model.to(device)

    tokenizer = Tokenizer(
        name=train_config.tokenizer_name,
        model_path=train_config.tokenizer_path,
    )

    def generate_from_prompt(prompt_text: str) -> str:
        ids = tokenizer.encode(prompt_text)
        input_ids = torch.tensor([ids], device=device)

        output_ids = generate(
            model,
            input_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            eos_id=tokenizer.eos_id,
        )

        return tokenizer.decode(output_ids[0].tolist())

    if args.prompt:
        print(generate_from_prompt(args.prompt))
    else:
        print("Interactive generation (Ctrl+C to exit)")
        print("-" * 40)
        while True:
            try:
                prompt = input("\nPrompt: ")
                if not prompt.strip():
                    continue
                output = generate_from_prompt(prompt)
                print(f"\n{output}")
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                break


if __name__ == "__main__":
    main()
