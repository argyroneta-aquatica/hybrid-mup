"""S4D diagonal SSM kernel — FFT-based convolution for training, recurrence for inference.

S4D uses a diagonal state matrix A (complex), making the kernel computation
reducible to element-wise operations. Training uses FFT convolution; inference
uses the recurrence form.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class S4DKernel(nn.Module):
    """S4D: Diagonal Structured State Space with FFT convolution.

    Fixed A matrix (HiPPO initialization), learnable B, C, dt.
    """

    def __init__(self, d_inner: int, d_state: int = 64, dt_min: float = 0.001, dt_max: float = 0.1):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state

        # HiPPO-inspired diagonal A initialization (complex)
        # A_k = -1/2 + i * pi * k
        real_part = torch.full((d_inner, d_state), -0.5)
        imag_part = math.pi * torch.arange(d_state).float().unsqueeze(0).expand(d_inner, -1)
        A = torch.complex(real_part, imag_part)
        self.A_log = nn.Parameter(torch.log(-A.real))  # log of negative real part
        self.A_imag = nn.Parameter(A.imag)

        # Learnable B, C (complex)
        self.B_re = nn.Parameter(torch.randn(d_inner, d_state) * 0.5)
        self.B_im = nn.Parameter(torch.randn(d_inner, d_state) * 0.5)
        self.C_re = nn.Parameter(torch.randn(d_inner, d_state) * 0.5)
        self.C_im = nn.Parameter(torch.randn(d_inner, d_state) * 0.5)

        # Log timestep
        log_dt = torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)

        self.D = nn.Parameter(torch.ones(d_inner))

    def _get_A(self) -> torch.Tensor:
        """Reconstruct complex diagonal A."""
        return torch.complex(-torch.exp(self.A_log), self.A_imag)

    def _get_B(self) -> torch.Tensor:
        return torch.complex(self.B_re, self.B_im)

    def _get_C(self) -> torch.Tensor:
        return torch.complex(self.C_re, self.C_im)

    def _compute_kernel(self, L: int) -> torch.Tensor:
        """Compute convolution kernel of length L via closed-form.

        For diagonal SSM: K[t] = C * A^t * B (element-wise in state dim).
        """
        dt = torch.exp(self.log_dt)  # (D,)
        A = self._get_A()  # (D, N)
        B = self._get_B()  # (D, N)
        C = self._get_C()  # (D, N)

        # Discretize: dA = exp(A * dt)
        dA = torch.exp(A * dt.unsqueeze(-1))  # (D, N) complex
        dB = B * dt.unsqueeze(-1)  # (D, N) complex

        # Vandermonde: K[t] = C * dA^t * dB, summed over state dim
        # dA^t for t = 0, ..., L-1
        powers = torch.arange(L, device=A.device).float()  # (L,)
        # dA: (D, N) -> (D, N, 1), powers: (1, 1, L)
        vand = dA.unsqueeze(-1) ** powers.unsqueeze(0).unsqueeze(0)  # (D, N, L)
        kernel = (C.unsqueeze(-1) * vand * dB.unsqueeze(-1)).sum(dim=1)  # (D, L)
        return kernel.real.float()  # (D, L)

    def forward(
        self,
        x: torch.Tensor,
        ssm_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, D)
            ssm_state: (B, D, N) complex recurrent state for inference

        Returns:
            y: (B, L, D)
            new_state: (B, D, N) complex
        """
        B_batch, L, D = x.shape

        if ssm_state is not None and L == 1:
            return self._step(x, ssm_state)

        # FFT convolution for training
        kernel = self._compute_kernel(L)  # (D, L)

        # FFT-based convolution: x (B, D, L), kernel (D, L)
        x_t = x.transpose(1, 2)  # (B, D, L)
        fft_len = 2 * L  # zero-pad for linear (not circular) convolution
        X = torch.fft.rfft(x_t.float(), n=fft_len, dim=-1)
        K = torch.fft.rfft(kernel.float(), n=fft_len, dim=-1)
        y = torch.fft.irfft(X * K.unsqueeze(0), n=fft_len, dim=-1)[..., :L]
        y = y.transpose(1, 2).type_as(x)  # (B, L, D)

        # Skip connection
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)

        # Compute final recurrent state for potential inference continuation
        dt = torch.exp(self.log_dt)
        A = self._get_A()
        B_param = self._get_B()
        dA = torch.exp(A * dt.unsqueeze(-1))

        if ssm_state is None:
            state = torch.zeros(B_batch, D, self.d_state, dtype=torch.cfloat, device=x.device)
        else:
            state = ssm_state

        # Compute end state by scanning (for cache continuity)
        dB = B_param * dt.unsqueeze(-1)
        for t in range(L):
            state = state * dA.unsqueeze(0) + dB.unsqueeze(0) * x[:, t, :, None].to(state.dtype)

        return y, state

    def _step(
        self,
        x: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single recurrent step for inference."""
        dt = torch.exp(self.log_dt)
        A = self._get_A()
        B_param = self._get_B()
        C = self._get_C()

        dA = torch.exp(A * dt.unsqueeze(-1))  # (D, N)
        dB = B_param * dt.unsqueeze(-1)  # (D, N)

        x_squeezed = x.squeeze(1)  # (B, D)

        state = ssm_state * dA.unsqueeze(0) + dB.unsqueeze(0) * x_squeezed.unsqueeze(-1).to(ssm_state.dtype)
        y = (state * C.unsqueeze(0)).sum(-1).real.float()  # (B, D)
        y = y + x_squeezed * self.D.unsqueeze(0)

        return y.unsqueeze(1).type_as(x), state
