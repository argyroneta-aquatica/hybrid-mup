"""CausalConv1d's single-token step: the CUDA kernel path against the PyTorch path.

Generation feeds one token at a time with a conv_state cache. With causal-conv1d installed and
the input on a GPU, that step goes through causal_conv1d_update, which shifts the state in place
and returns only the output; the PyTorch path builds a new state. Both must give the same output
and the same new state, and neither may change the cache it was given.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch

from model.layers.conv1d import HAS_CUDA_CAUSAL_CONV1D, CausalConv1d

needs_kernel = pytest.mark.skipif(not (torch.cuda.is_available() and HAS_CUDA_CAUSAL_CONV1D),
                                  reason="needs a GPU and the causal-conv1d CUDA kernel")


@needs_kernel
@pytest.mark.parametrize("d_conv", [2, 4])
def test_step_matches_pytorch(d_conv):
    torch.manual_seed(0)
    B, D = 3, 64
    conv = CausalConv1d(D, d_conv=d_conv, use_cuda=True).cuda()
    assert conv.use_cuda
    x = torch.randn(B, 1, D, device="cuda")
    state = torch.randn(B, D, d_conv - 1, device="cuda")
    before = state.clone()

    out_cuda, new_cuda = conv(x, state)
    conv.use_cuda = False
    out_ref, new_ref = conv(x, state)

    assert out_cuda.shape == out_ref.shape == (B, 1, D)
    assert new_cuda.shape == new_ref.shape == (B, D, d_conv - 1)
    torch.testing.assert_close(out_cuda, out_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(new_cuda, new_ref)
    assert torch.equal(state, before)  # the cache passed in is left alone


@needs_kernel
def test_steps_continue_a_full_sequence():
    """Prompt with the full-sequence kernel, then step: same outputs as one pass over everything."""
    torch.manual_seed(0)
    B, D, L, d_conv = 2, 32, 9, 4
    conv = CausalConv1d(D, d_conv=d_conv, use_cuda=True).cuda()
    x = torch.randn(B, L, D, device="cuda")
    full, _ = conv(x)
    out, state = conv(x[:, :5])
    outs = [out]
    for t in range(5, L):
        o, state = conv(x[:, t:t + 1], state)
        outs.append(o)
    torch.testing.assert_close(torch.cat(outs, dim=1), full, rtol=1e-4, atol=1e-5)
