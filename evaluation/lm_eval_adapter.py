"""Adapter to plug HybridLM into EleutherAI lm-evaluation-harness."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

from model.config import ModelConfig
from model.hybrid_lm import HybridLM
from utils.checkpoint import load_checkpoint


@register_model("hybrid-lm")
class HybridLMAdapter(LM):
    """lm-eval-harness adapter for HybridLM.

    Usage with lm_eval:
        model = HybridLMAdapter(config_path="configs/base_small.yaml",
                                checkpoint_path="checkpoints/best.pt")
    """

    def __init__(
        self,
        config_path: str | None = None,
        checkpoint_path: str | None = None,
        device: str = "auto",
        batch_size: int = 1,
        max_length: int | None = None,
        # Accept kwargs from lm-eval CLI
        **kwargs,
    ):
        super().__init__()

        if config_path is None:
            raise ValueError("config_path is required")

        self._config = ModelConfig.from_yaml(config_path)
        self._model = HybridLM(self._config)

        if checkpoint_path is not None:
            if device == "auto":
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                dev = device
            load_checkpoint(checkpoint_path, self._model, device=torch.device(dev))

        if device == "auto":
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self._device = torch.device(device)

        self._model = self._model.to(self._device)
        self._model.eval()

        self._batch_size = batch_size
        self._max_length = max_length or self._config.max_seq_len

        # Tokenizer
        from data.tokenizer import Tokenizer
        self._tokenizer = Tokenizer("tiktoken")

    @property
    def eot_token_id(self) -> int:
        return self._tokenizer.eos_id

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return 256

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> torch.device:
        return self._device

    def tok_encode(self, string: str, **kwargs) -> list[int]:
        return self._tokenizer.encode(string)

    def tok_decode(self, tokens: list[int], **kwargs) -> str:
        return self._tokenizer.decode(tokens)

    def _loglikelihood_tokens(
        self,
        requests: list[tuple[tuple[str, str], list[int], list[int]]],
        disable_tqdm: bool = False,
    ) -> list[tuple[float, bool]]:
        results = []
        for _, context_enc, continuation_enc in requests:
            # Combine context and continuation
            input_ids = (context_enc + continuation_enc)[-(self._max_length):]
            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self._device)

            with torch.no_grad():
                output = self._model(input_tensor)
                logits = output["logits"]

            # Get log probs for the continuation tokens
            # logits shape: (1, L, V), shift by 1 for next-token prediction
            shift_logits = logits[:, :-1, :]
            shift_labels = input_tensor[:, 1:]

            log_probs = F.log_softmax(shift_logits, dim=-1)

            # Sum log probs over continuation tokens only
            ctx_len = len(context_enc) - 1  # -1 because of the shift
            cont_len = len(continuation_enc)

            if ctx_len < 0:
                ctx_len = 0

            cont_log_probs = log_probs[0, ctx_len : ctx_len + cont_len]
            cont_labels = shift_labels[0, ctx_len : ctx_len + cont_len]

            token_log_probs = cont_log_probs.gather(1, cont_labels.unsqueeze(1)).squeeze(1)
            total_log_prob = token_log_probs.sum().item()

            # Check if greedy would match
            greedy_tokens = cont_log_probs.argmax(dim=-1)
            is_greedy = (greedy_tokens == cont_labels).all().item()

            results.append((total_log_prob, bool(is_greedy)))

        return results

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        new_requests = []
        for req in requests:
            context, continuation = req.args
            context_enc = self.tok_encode(context)
            continuation_enc = self.tok_encode(continuation)
            new_requests.append(((context, continuation), context_enc, continuation_enc))

        return self._loglikelihood_tokens(new_requests)

    def loglikelihood_rolling(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        results = []
        for req in requests:
            (string,) = req.args
            token_ids = self.tok_encode(string)

            # Process in chunks of max_length
            total_log_prob = 0.0
            for i in range(0, len(token_ids), self._max_length):
                chunk = token_ids[i : i + self._max_length]
                if len(chunk) < 2:
                    continue

                input_tensor = torch.tensor([chunk], dtype=torch.long, device=self._device)

                with torch.no_grad():
                    output = self._model(input_tensor)
                    logits = output["logits"]

                shift_logits = logits[:, :-1, :]
                shift_labels = input_tensor[:, 1:]
                log_probs = F.log_softmax(shift_logits, dim=-1)
                token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(2)).squeeze(2)
                total_log_prob += token_log_probs.sum().item()

            results.append((total_log_prob, True))

        return results

    def generate_until(self, requests: list[Instance]) -> list[str]:
        from evaluation.generate import generate

        results = []
        for req in requests:
            context, gen_kwargs = req.args
            until = gen_kwargs.get("until", [self._tokenizer.decode([self.eot_token_id])])
            max_gen = gen_kwargs.get("max_gen_toks", self.max_gen_toks)

            token_ids = self.tok_encode(context)
            input_tensor = torch.tensor([token_ids], dtype=torch.long, device=self._device)

            output_ids = generate(
                self._model,
                input_tensor,
                max_new_tokens=max_gen,
                temperature=0.0,
                eos_token_id=self.eot_token_id,
            )

            # Decode only the generated part
            gen_tokens = output_ids[0, len(token_ids) :].tolist()
            gen_text = self.tok_decode(gen_tokens)

            # Truncate at first stop string
            for stop in until:
                if stop in gen_text:
                    gen_text = gen_text[: gen_text.index(stop)]
                    break

            results.append(gen_text)

        return results
