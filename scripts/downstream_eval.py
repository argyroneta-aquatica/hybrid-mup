"""Downstream evaluation using lm-evaluation-harness.

Loads a trained checkpoint and evaluates on standard benchmarks:
HellaSwag, PIQA, WinoGrande, ARC-Easy, ARC-Challenge, LAMBADA.

Prerequisites:
    pip install lm-eval>=0.4

Usage:
    python scripts/downstream_eval.py \
        --checkpoint results/fineweb_stage2/mhmh_mup/final.pt \
        --tasks hellaswag,piqa,winogrande,arc_easy,arc_challenge,lambada_openai \
        --batch-size 16

    # Quick test (single task):
    python scripts/downstream_eval.py \
        --checkpoint results/fineweb_stage2/mhmh_mup/final.pt \
        --tasks piqa --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from model.hybrid_lm import HybridLM
from parameterization.config_builder import (
    build_phase2a_model_config,
    build_phase2b_model_config,
    build_nemotron_model_config,
    PHASE2A_ARCHS,
    PHASE2B_ARCHS,
)
from parameterization.schemes import apply_parameterization


# Standard benchmark suite (same as Mamba, Pythia, Hymba papers)
DEFAULT_TASKS = "hellaswag,piqa,winogrande,arc_easy,arc_challenge,lambada_openai"


class HybridLMWrapper:
    """Wraps HybridLM for lm-evaluation-harness compatibility.

    lm-eval expects a model with specific methods. This wrapper provides
    the interface while delegating to our HybridLM.
    """

    def __init__(self, model, tokenizer, device, max_length=2048):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.model.eval()

    @property
    def eot_token_id(self):
        return self.tokenizer.eot_token

    @property
    def max_gen_toks(self):
        return 256

    @property
    def batch_size(self):
        return self._batch_size

    @batch_size.setter
    def batch_size(self, val):
        self._batch_size = val

    def tok_encode(self, string):
        return self.tokenizer.encode(string)

    def tok_decode(self, tokens):
        return self.tokenizer.decode(tokens)

    @torch.no_grad()
    def _model_call(self, inps):
        result = self.model(inps.to(self.device))
        return result["logits"]

    @torch.no_grad()
    def _model_generate(self, context, max_length, eos_token_id):
        raise NotImplementedError("Generation not needed for zero-shot eval")


def load_checkpoint(checkpoint_path: str, device: torch.device):
    """Load model from a Stage 2 checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config_dict = ckpt["config"]

    arch = config_dict["arch"]
    width = config_dict["width"]
    depth = config_dict["depth"]
    vocab_size = config_dict["vocab_size"]
    scheme = config_dict.get("scheme", "mup_naive")
    seq_len = config_dict.get("seq_len", 2048)

    if arch in PHASE2A_ARCHS:
        config = build_phase2a_model_config(
            arch=arch, depth=depth, width=width, vocab_size=vocab_size,
            depth_scaling=False, ssm_split_projections=False,
        )
    elif arch in PHASE2B_ARCHS:
        config = build_phase2b_model_config(
            arch=arch, depth=depth, width=width, vocab_size=vocab_size,
            depth_scaling=False, hybrid_mode="parallel", hybrid_merge="add",
            ssm_split_projections=False,
        )
    elif arch == "NEMOTRON":
        # gqa_ratio is saved by scripts/nemotron/run.py; default to 4 (the
        # production-faithful GQA reproduction reported in §4.4 / Table tab:nemotron).
        gqa_ratio = config_dict.get("gqa_ratio", 4)
        config = build_nemotron_model_config(
            depth=depth, width=width, vocab_size=vocab_size,
            depth_scaling=False,
            ssm_split_projections=(scheme in ("mup_blockwise", "mup_blockwise_faithful")),
            gqa_ratio=gqa_ratio,
        )
    else:
        raise ValueError(f"Unknown arch '{arch}'")

    if seq_len > config.max_seq_len:
        object.__setattr__(config, "max_seq_len", seq_len)

    model = HybridLM(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded: {arch} d={depth} w={width} ({n_params/1e6:.1f}M params)")
    print(f"  scheme={scheme}, step={ckpt.get('step', '?')}")

    return model, config


def run_lm_eval(model, tokenizer, tasks, batch_size, device, num_fewshot=0):
    """Run lm-evaluation-harness."""
    try:
        import lm_eval
        from lm_eval import evaluator as lm_evaluator
        from lm_eval.models.huggingface import HFLM
    except ImportError:
        print("ERROR: lm-eval not installed. Run: pip install lm-eval>=0.4")
        sys.exit(1)

    # For lm-eval v0.4+, we need to use their model wrapper
    # Since our model isn't a HuggingFace model, we use the base LM class
    from lm_eval.api.model import LM

    class HybridLMEval(LM):
        def __init__(self, hybrid_model, tok, dev, batch):
            super().__init__()
            self._model = hybrid_model
            self._tokenizer = tok
            self._device = dev
            self._batch = batch

        @property
        def eot_token_id(self):
            return self._tokenizer.eot_token

        @property
        def max_length(self):
            return 2048

        @property
        def max_gen_toks(self):
            return 256

        @property
        def batch_size(self):
            return self._batch

        @property
        def device(self):
            return self._device

        def tok_encode(self, string, **kwargs):
            return self._tokenizer.encode(string)

        def tok_decode(self, tokens, **kwargs):
            return self._tokenizer.decode(tokens)

        def _model_call(self, inps):
            with torch.no_grad():
                result = self._model(inps.to(self._device))
            return result["logits"]

        def _model_generate(self, context, max_length, stop, **kwargs):
            raise NotImplementedError

        def loglikelihood(self, requests):
            # Implement log-likelihood for multiple-choice tasks
            results = []
            for req in requests:
                context, continuation = req.args
                ctx_enc = self.tok_encode(context)
                cont_enc = self.tok_encode(continuation)
                full_enc = ctx_enc + cont_enc

                inp = torch.tensor([full_enc[-self.max_length:]],
                                   dtype=torch.long, device=self._device)

                with torch.no_grad():
                    result = self._model(inp)
                logits = result["logits"][0]  # (seq, vocab)

                # Log-likelihood of continuation tokens
                ctx_len = len(ctx_enc)
                if ctx_len >= len(full_enc):
                    ctx_len = max(1, len(full_enc) - 1)

                cont_logits = logits[ctx_len - 1:-1]  # shift by 1
                cont_targets = torch.tensor(cont_enc[:len(cont_logits)],
                                            device=self._device)

                log_probs = torch.nn.functional.log_softmax(cont_logits, dim=-1)
                token_log_probs = log_probs.gather(1, cont_targets.unsqueeze(1)).squeeze(1)
                total_ll = token_log_probs.sum().item()

                is_greedy = (cont_logits.argmax(dim=-1) == cont_targets).all().item()
                results.append((total_ll, is_greedy))

            return results

        def loglikelihood_rolling(self, requests):
            results = []
            for req in requests:
                text = req.args[0]
                enc = self.tok_encode(text)

                inp = torch.tensor([enc[-self.max_length:]],
                                   dtype=torch.long, device=self._device)

                with torch.no_grad():
                    result = self._model(inp)
                logits = result["logits"][0]

                shift_logits = logits[:-1]
                shift_targets = torch.tensor(enc[1:len(shift_logits) + 1],
                                             device=self._device)

                log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
                token_log_probs = log_probs.gather(1, shift_targets.unsqueeze(1)).squeeze(1)
                results.append((token_log_probs.sum().item(),))

            return results

        def generate_until(self, requests):
            raise NotImplementedError("Generation tasks not supported")

    wrapper = HybridLMEval(model, tokenizer, device, batch_size)

    task_list = tasks.split(",")
    results = lm_evaluator.simple_evaluate(
        model=wrapper,
        tasks=task_list,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
    )

    return results


def main():
    parser = argparse.ArgumentParser(description="Downstream evaluation")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pt)")
    parser.add_argument("--tasks", type=str, default=DEFAULT_TASKS,
                        help="Comma-separated task list")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-fewshot", type=int, default=0,
                        help="Number of few-shot examples (default: 0 = zero-shot)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: next to checkpoint)")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model, config = load_checkpoint(args.checkpoint, device)

    # Load tokenizer — auto-detect from vocab size
    # vocab=50304: GPT-NeoX (Pythia), used for MHMH-NeoX on FineWeb-Edu 5B
    # vocab=50257: tiktoken gpt2 (legacy)
    # vocab=100277: tiktoken cl100k_base, used for MHMH-muP on FineWeb-Edu 20B
    if config.vocab_size == 50304:
        from transformers import AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m-deduped")
        class _NeoXWrapper:
            _tok = hf_tok
            vocab_size = hf_tok.vocab_size
            eot_token = hf_tok.eos_token_id
            eos_id = hf_tok.eos_token_id
            def encode(self, s): return self._tok.encode(s)
            def decode(self, ids): return self._tok.decode(ids)
        tokenizer = _NeoXWrapper()
        print(f"  Tokenizer: GPT-NeoX (EleutherAI/pythia-410m-deduped), vocab={tokenizer.vocab_size}")
    elif config.vocab_size <= 50304:
        from data.tokenizer import Tokenizer
        tokenizer = Tokenizer("tiktoken", encoding="gpt2")
        print(f"  Tokenizer: tiktoken gpt2 (vocab={tokenizer.vocab_size})")
    else:
        from data.tokenizer import Tokenizer
        tokenizer = Tokenizer("tiktoken")
        print(f"  Tokenizer: tiktoken cl100k_base (vocab={tokenizer.vocab_size})")

    print(f"\nEvaluating on: {args.tasks}")
    print(f"  batch_size={args.batch_size}, num_fewshot={args.num_fewshot}")
    print()

    # Run evaluation
    results = run_lm_eval(model, tokenizer, args.tasks, args.batch_size,
                          device, args.num_fewshot)

    # Print results
    print("\n" + "=" * 60)
    print("DOWNSTREAM EVALUATION RESULTS")
    print("=" * 60)

    task_results = results.get("results", {})
    for task, metrics in sorted(task_results.items()):
        acc = metrics.get("acc,none", metrics.get("acc", None))
        acc_norm = metrics.get("acc_norm,none", metrics.get("acc_norm", None))
        ppl = metrics.get("perplexity,none", metrics.get("word_perplexity,none", None))

        line = f"  {task:>25s}:"
        if acc is not None:
            line += f"  acc={100*acc:.1f}%"
        if acc_norm is not None:
            line += f"  acc_norm={100*acc_norm:.1f}%"
        if ppl is not None:
            line += f"  ppl={ppl:.2f}"
        print(line)

    # Average accuracy
    accs = [m.get("acc_norm,none", m.get("acc,none", m.get("acc_norm", m.get("acc"))))
            for m in task_results.values()
            if any(k in m for k in ["acc,none", "acc", "acc_norm,none", "acc_norm"])]
    accs = [a for a in accs if a is not None]
    if accs:
        avg = sum(accs) / len(accs)
        print(f"\n  {'Average':>25s}:  {100*avg:.1f}%")

    # Save results
    output_path = args.output
    if output_path is None:
        ckpt_dir = Path(args.checkpoint).parent
        output_path = str(ckpt_dir / "downstream_eval.json")

    with open(output_path, "w") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "tasks": args.tasks,
            "num_fewshot": args.num_fewshot,
            "results": task_results,
            "average_acc": sum(accs) / len(accs) if accs else None,
        }, f, indent=2, default=str)

    print(f"\n  Saved: {output_path}")


if __name__ == "__main__":
    main()
