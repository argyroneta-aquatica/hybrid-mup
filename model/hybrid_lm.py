"""Top-level hybrid language model: embed → blocks → LM head."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from model.block_registry import build_blocks
from model.blocks.attn_block import AttentionBlock
from model.blocks.hybrid_block import HybridBlock
from model.blocks.transformer_block import TransformerBlock
from model.config import ModelConfig
from model.layers.rmsnorm import RMSNorm
from model.layers.rope import precompute_freqs_cis


class HybridLM(nn.Module):
    """Hybrid Transformer + SSM language model.

    Architecture:
        token_embed -> [block_0, block_1, ..., block_N] -> final_norm -> lm_head

    The block types are determined by config.layer_pattern.
    No absolute positional embeddings: Transformer blocks use RoPE,
    SSM blocks are inherently sequential.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(build_blocks(config))
        self.final_norm = RMSNorm(config.d_model)

        # LM head (optionally tied with embedding)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embed.weight

        # Precompute RoPE frequencies
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(config.head_dim, config.max_seq_len * 2, config.rope_theta),
            persistent=False,
        )

        # Depth-μP: scale residual branch by 1/sqrt(n_layers)
        if config.depth_scaling:
            self.depth_scale = 1.0 / math.sqrt(config.n_layers)
        else:
            self.depth_scale = 1.0

        self.apply(self._init_weights)
        self._reinit_special_params()
        self.gradient_checkpointing = False

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.init_std
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def _reinit_special_params(self) -> None:
        """Re-apply special initializations that _init_weights would clobber."""
        from model.layers.selective_scan import SelectiveScan

        for module in self.modules():
            if isinstance(module, SelectiveScan):
                with torch.no_grad():
                    dt_init = torch.exp(
                        torch.rand(module.d_inner)
                        * (torch.log(torch.tensor(0.1)) - torch.log(torch.tensor(0.001)))
                        + torch.log(torch.tensor(0.001))
                    )
                    module.dt_proj.bias.copy_(dt_init + torch.log(-torch.expm1(-dt_init)))

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        inference_caches: list[dict] | None = None,
    ) -> dict:
        """
        Args:
            input_ids: (B, L) token indices
            targets: (B, L) target token indices for loss computation
            inference_caches: list of cache dicts, one per block

        Returns:
            dict with keys: "logits", optionally "loss", "caches"
        """
        B, L = input_ids.shape
        x = self.token_embed(input_ids)

        # Get RoPE frequencies for this sequence length
        # For inference with cache, we need to offset by cache length
        start_pos = 0
        if inference_caches is not None and inference_caches[0] is not None:
            # Determine start position from first transformer block's KV cache
            for i, cache in enumerate(inference_caches):
                if cache is not None and "kv_cache" in cache:
                    start_pos = cache["kv_cache"][0].shape[1]
                    break
                if cache is not None and "attn" in cache and cache["attn"] is not None:
                    if "kv_cache" in cache["attn"]:
                        start_pos = cache["attn"]["kv_cache"][0].shape[1]
                        break

        freqs_cis = self.freqs_cis[start_pos : start_pos + L]

        # Causal mask
        mask = None
        if L > 1:
            mask = torch.tril(torch.ones(L, L, device=x.device, dtype=torch.bool))
            mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)

        new_caches = []
        for i, block in enumerate(self.blocks):
            cache_i = None
            if inference_caches is not None:
                cache_i = inference_caches[i]

            x_prev = x
            if self.gradient_checkpointing and self.training:
                if isinstance(block, (TransformerBlock, HybridBlock, AttentionBlock)):
                    x, new_cache = torch_checkpoint(
                        block, x, freqs_cis=freqs_cis, mask=mask, inference_cache=None,
                        use_reentrant=False,
                    )
                else:
                    x, new_cache = torch_checkpoint(
                        block, x, inference_cache=None,
                        use_reentrant=False,
                    )
            else:
                if isinstance(block, (TransformerBlock, HybridBlock, AttentionBlock)):
                    x, new_cache = block(x, freqs_cis=freqs_cis, mask=mask, inference_cache=cache_i)
                else:
                    x, new_cache = block(x, inference_cache=cache_i)

            # Depth-μP: rescale residual branch. Blocks do x + residual internally,
            # so we extract and rescale: x = x_prev + scale * (x - x_prev)
            if self.depth_scale != 1.0:
                x = x_prev + self.depth_scale * (x - x_prev)

            new_caches.append(new_cache)

        x = self.final_norm(x)

        if targets is not None:
            # Chunked cross-entropy: compute lm_head + loss in chunks to avoid
            # materializing the full (B, L, vocab_size) logits tensor.
            chunk_size = 128
            total_loss = torch.zeros((), device=x.device, dtype=torch.float32)
            total_tokens = 0
            for start in range(0, L, chunk_size):
                end = min(start + chunk_size, L)
                chunk_logits = self.lm_head(x[:, start:end])
                chunk_targets = targets[:, start:end].reshape(-1)
                chunk_loss = F.cross_entropy(
                    chunk_logits.reshape(-1, chunk_logits.size(-1)),
                    chunk_targets,
                    ignore_index=-1,
                    reduction="sum",
                )
                total_loss += chunk_loss
                total_tokens += (chunk_targets != -1).sum().item()
            loss = total_loss / max(total_tokens, 1)
            return {"loss": loss, "caches": new_caches}

        logits = self.lm_head(x)
        return {"logits": logits, "caches": new_caches}
