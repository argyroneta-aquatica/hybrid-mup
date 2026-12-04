"""Mamba selective scan with CUDA kernel support.

Implements the S6 selective scan mechanism where A, B, C, delta are
input-dependent (selective), making this NOT a linear time-invariant system.

Training: mamba-ssm CUDA kernel (if available) or PyTorch parallel scan fallback.
Inference: sequential recurrence for O(1) per step.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Try importing mamba-ssm CUDA kernels
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    HAS_CUDA_SELECTIVE_SCAN = True
except ImportError:
    HAS_CUDA_SELECTIVE_SCAN = False


def _parallel_scan(dA: torch.Tensor, dBx: torch.Tensor) -> torch.Tensor:
    """Parallel associative scan (Blelloch scan) for SSM.

    Computes the recurrence h[t] = dA[t] * h[t-1] + dBx[t] for all t
    in O(L * log(L)) work and O(log(L)) sequential depth, instead of
    O(L) sequential steps.

    Args:
        dA:  (B, L, D, N) — discretized state transition
        dBx: (B, L, D, N) — discretized input contribution

    Returns:
        states: (B, L, D, N) — all hidden states h[1..L]
    """
    # Pad L to next power of 2 for clean binary tree reduction
    B, L, D, N = dA.shape
    pad = 0
    L_orig = L
    if L & (L - 1) != 0:
        # Not a power of 2 — pad to next power of 2
        next_pow2 = 1 << (L - 1).bit_length()
        pad = next_pow2 - L
        # Pad with identity element: dA=1 (no decay), dBx=0 (no input)
        dA = F.pad(dA, (0, 0, 0, 0, 0, pad), value=1.0)
        dBx = F.pad(dBx, (0, 0, 0, 0, 0, pad), value=0.0)
        L = next_pow2

    # Work on contiguous copies
    a = dA.clone()
    b = dBx.clone()

    # Up-sweep (reduce) phase
    steps = L.bit_length() - 1 if isinstance(L, int) else int(L).bit_length() - 1
    for d in range(steps):
        stride = 1 << (d + 1)
        half = 1 << d
        # Indices of elements being combined
        idx = torch.arange(stride - 1, L, stride, device=dA.device)
        idx_prev = idx - half
        # Associative combine: (a2, b2) o (a1, b1) = (a2*a1, a2*b1 + b2)
        b[:, idx] = a[:, idx] * b[:, idx_prev] + b[:, idx]
        a[:, idx] = a[:, idx] * a[:, idx_prev]

    # The last element now has the correct value; set root to zero for down-sweep
    a[:, -1] = 0
    b[:, -1] = 0

    # Down-sweep phase
    for d in range(steps - 1, -1, -1):
        stride = 1 << (d + 1)
        half = 1 << d
        idx = torch.arange(stride - 1, L, stride, device=dA.device)
        idx_prev = idx - half
        # Save left child
        a_left = a[:, idx_prev].clone()
        b_left = b[:, idx_prev].clone()
        # Left child gets parent
        a[:, idx_prev] = a[:, idx].clone()
        b[:, idx_prev] = b[:, idx].clone()
        # Right child: combine parent with saved left
        b[:, idx] = a[:, idx] * b_left + b[:, idx]
        a[:, idx] = a[:, idx] * a_left

    # b now contains the exclusive prefix scan; shift to get inclusive scan
    # inclusive[t] = dA[t] * exclusive[t] + dBx[t]
    states = dA * b + dBx

    # Remove padding
    if pad > 0:
        states = states[:, :L_orig]

    return states


class SelectiveScan(nn.Module):
    """Mamba-style selective scan (S6).

    Maps (B, L, D_inner) -> (B, L, D_inner) via input-dependent SSM.
    Uses mamba-ssm CUDA kernels when available and use_cuda=True.
    """

    def __init__(
        self,
        d_inner: int,
        d_state: int = 16,
        dt_rank: int = 48,
        split_projections: bool = False,
        use_cuda: bool = True,
        true_zoh: bool = False,
    ):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank
        self.split_projections = split_projections
        self.true_zoh = true_zoh
        # The fused kernels only implement simplified/Euler ZOH, so true ZOH forces
        # the pure-PyTorch scan (which reads self.use_cuda via forward()'s dispatch).
        self.use_cuda = use_cuda and HAS_CUDA_SELECTIVE_SCAN and not true_zoh

        if use_cuda and not HAS_CUDA_SELECTIVE_SCAN:
            logger.info("mamba-ssm not available, falling back to PyTorch selective scan")
        if true_zoh:
            logger.info("true_zoh=True: using pure-PyTorch scan with ZOH input discretization")

        # Parameters for input-dependent projections
        # A is parameterized in log-space for stability
        self.A_log = nn.Parameter(torch.randn(d_inner, d_state))
        self.D = nn.Parameter(torch.ones(d_inner))

        # Input-dependent projections: x -> (dt, B, C)
        if split_projections:
            # Separate projections for independent LR scaling under block-wise μP
            self.dt_input_proj = nn.Linear(d_inner, dt_rank, bias=False)
            self.B_proj = nn.Linear(d_inner, d_state, bias=False)
            self.C_proj = nn.Linear(d_inner, d_state, bias=False)
        else:
            self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)

        # Initialize dt bias for stability (inverse softplus of range [0.001, 0.1])
        with torch.no_grad():
            dt_init = torch.exp(
                torch.rand(d_inner) * (torch.log(torch.tensor(0.1)) - torch.log(torch.tensor(0.001)))
                + torch.log(torch.tensor(0.001))
            )
            # Inverse softplus
            self.dt_proj.bias.copy_(dt_init + torch.log(-torch.expm1(-dt_init)))

    def forward(
        self,
        x: torch.Tensor,
        ssm_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, d_inner)
            ssm_state: (B, d_inner, d_state) recurrent state for inference

        Returns:
            y: (B, L, d_inner)
            new_state: (B, d_inner, d_state)
        """
        B, L, D = x.shape
        N = self.d_state

        # Compute input-dependent parameters
        A = -torch.exp(self.A_log.float())  # (D, N)
        D_skip = self.D.float()

        if self.split_projections:
            dt = self.dt_input_proj(x)  # (B, L, dt_rank)
            B_param = self.B_proj(x)     # (B, L, N)
            C = self.C_proj(x)           # (B, L, N)
        else:
            x_dbl = self.x_proj(x)  # (B, L, dt_rank + 2*N)
            dt, B_param, C = x_dbl.split([self.dt_rank, N, N], dim=-1)

        if ssm_state is not None and L == 1:
            dt = F.softplus(self.dt_proj(dt))  # (B, L, D)
            return self._step(x, dt, A, B_param, C, D_skip, ssm_state)

        if self.use_cuda and x.is_cuda:
            return self._scan_cuda(x, dt, A, B_param, C, D_skip)

        dt = F.softplus(self.dt_proj(dt))  # (B, L, D)
        return self._scan(x, dt, A, B_param, C, D_skip, ssm_state)

    def _scan_cuda(
        self,
        x: torch.Tensor,
        dt_raw: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA kernel scan via mamba-ssm.

        The CUDA kernel handles discretization internally, so we pass
        raw dt (before softplus) and let delta_softplus=True handle it.
        The bias is passed separately via delta_bias to avoid double-counting
        (matching the reference Mamba implementation pattern).
        """
        # dt_raw: (B, L, dt_rank) — not yet projected
        # Apply dt_proj weight WITHOUT bias — bias is passed separately to kernel
        delta = F.linear(dt_raw, self.dt_proj.weight)  # (B, L, D) — no bias

        # Transpose to (B, D, L) layout expected by CUDA kernel
        u = x.transpose(1, 2).contiguous()       # (B, D, L)
        delta = delta.transpose(1, 2).contiguous()  # (B, D, L)
        B_t = B.transpose(1, 2).contiguous()      # (B, N, L)
        C_t = C.transpose(1, 2).contiguous()      # (B, N, L)

        y, last_state = selective_scan_fn(
            u, delta, A, B_t, C_t,
            D=D,
            z=None,
            delta_bias=self.dt_proj.bias.float(),
            delta_softplus=True,
            return_last_state=True,
        )
        # y: (B, D, L), last_state: (B, D, N)
        return y.transpose(1, 2), last_state

    def _scan(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        ssm_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Parallel scan for training (pure PyTorch fallback)."""
        batch, L, d_inner = x.shape
        N = self.d_state

        # Discretize. dA = exp(dt*A) for both schemes; the INPUT term differs:
        #   simplified/Euler: dB = dt*B
        #   true ZOH:         dB = A^{-1}(exp(dt*A) - I) B = (expm1(dt*A)/A) B
        # A < 0 (A = -exp(A_log)) so /A is safe; expm1 is numerically stable and
        # reduces to dt*B as dt->0. dt: (B,L,D), A: (D,N) -> (B,L,D,N).
        dt_A = dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0)  # (B, L, D, N)
        dA = torch.exp(dt_A)
        if self.true_zoh:
            dBx = (torch.expm1(dt_A) / A.unsqueeze(0).unsqueeze(0)) * B.unsqueeze(2) * x.unsqueeze(-1)
        else:
            dBx = dt.unsqueeze(-1) * B.unsqueeze(2) * x.unsqueeze(-1)  # (B, L, D, N)

        # Parallel associative scan — O(log L) depth instead of O(L)
        states = _parallel_scan(dA, dBx)  # (B, L, D, N)

        # Output: y[t] = C[t] . h[t]
        y = (states * C.unsqueeze(2)).sum(-1)  # (B, L, D)
        y = y + x * D.unsqueeze(0).unsqueeze(0)  # skip connection

        # Return final state for potential inference continuation
        final_state = states[:, -1]  # (B, D, N)
        return y, final_state

    def _step(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step recurrence for inference."""
        # All inputs have L=1, squeeze it
        x = x.squeeze(1)  # (B, d_inner)
        dt = dt.squeeze(1)  # (B, d_inner)
        B = B.squeeze(1)  # (B, N)
        C = C.squeeze(1)  # (B, N)

        dt_A = dt.unsqueeze(-1) * A.unsqueeze(0)  # (B, D, N)
        dA = torch.exp(dt_A)
        if self.true_zoh:
            dB = (torch.expm1(dt_A) / A.unsqueeze(0)) * B.unsqueeze(1)  # (B, D, N)
        else:
            dB = dt.unsqueeze(-1) * B.unsqueeze(1)  # (B, D, N)

        state = ssm_state * dA + dB * x.unsqueeze(-1)  # (B, D, N)
        y = (state * C.unsqueeze(1)).sum(-1)  # (B, D)
        y = y + x * D.unsqueeze(0)

        return y.unsqueeze(1), state  # (B, 1, D), (B, D, N)
