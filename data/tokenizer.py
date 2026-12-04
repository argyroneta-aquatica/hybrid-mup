"""Tokenizer wrapper supporting tiktoken and SentencePiece."""

from __future__ import annotations

from pathlib import Path


class Tokenizer:
    """Unified tokenizer interface."""

    def __init__(
        self,
        name: str = "tiktoken",
        model_path: str | None = None,
        encoding: str | None = None,
    ):
        self.name = name
        if name == "tiktoken":
            import tiktoken
            enc_name = encoding or "cl100k_base"
            self._tok = tiktoken.get_encoding(enc_name)
            self._vocab_size = self._tok.n_vocab
        elif name == "sentencepiece":
            import sentencepiece as spm
            if model_path is None:
                raise ValueError("model_path required for sentencepiece tokenizer")
            self._tok = spm.SentencePieceProcessor()
            self._tok.Load(str(model_path))
            self._vocab_size = self._tok.GetPieceSize()
        else:
            raise ValueError(f"Unknown tokenizer: {name}")

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def eos_id(self) -> int:
        if self.name == "tiktoken":
            return self._tok.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]
        return self._tok.eos_id()

    @property
    def bos_id(self) -> int:
        if self.name == "tiktoken":
            return self.eos_id  # tiktoken has no separate BOS
        return self._tok.bos_id()

    def encode(self, text: str) -> list[int]:
        if self.name == "tiktoken":
            return self._tok.encode(text, allowed_special={"<|endoftext|>"})
        return self._tok.Encode(text)

    def decode(self, ids: list[int]) -> str:
        if self.name == "tiktoken":
            return self._tok.decode(ids)
        return self._tok.Decode(ids)
