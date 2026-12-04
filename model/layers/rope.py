"""Rotary Positional Embeddings (RoPE)."""

import torch


def precompute_freqs_cis(
    dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Precompute complex exponentials for RoPE.

    Returns complex tensor of shape (max_seq_len, dim // 2).
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)  # e^(i * freqs)


def apply_rotary_emb(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to input tensor.

    Args:
        x: (B, L, H, D) where D is head_dim
        freqs_cis: (L, D//2) complex tensor
    Returns:
        Rotated tensor, same shape as x.
    """
    # Reshape x to complex: (B, L, H, D//2, 2) -> complex (B, L, H, D//2)
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    # Broadcast freqs_cis: (1, L, 1, D//2)
    freqs = freqs_cis[None, :x_complex.shape[1], None, :]
    x_rotated = x_complex * freqs
    # Back to real: (B, L, H, D//2) complex -> (B, L, H, D//2, 2) -> (B, L, H, D)
    return torch.view_as_real(x_rotated).flatten(-2).type_as(x)
