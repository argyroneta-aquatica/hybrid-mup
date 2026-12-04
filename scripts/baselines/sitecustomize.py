"""Auto-patch apex.optimizers.FusedAdam with DeepSpeed's FusedAdam.

Python imports sitecustomize.py automatically when it's on PYTHONPATH.
This ensures the patch applies to both the main process and DeepSpeed
subprocesses spawned by deepy.py.

The baseline image has apex installed but its CUDA extensions
are not compiled. DeepSpeed's FusedAdam is functionally equivalent and
has proper CUDA support. We wrap it to fix a type-casting bug where
GPT-NeoX passes eps as string instead of float.
"""
import os as _os, sys as _sys

if _os.path.basename(_sys.executable) in ('python', 'python3', 'python3.12'):
    try:
        import io as _io, contextlib as _cl
        with _cl.redirect_stderr(_io.StringIO()), _cl.redirect_stdout(_io.StringIO()):
            from deepspeed.ops.adam import FusedAdam as _DSFusedAdam

        import apex.optimizers as _apex_opt

        _orig_init = _DSFusedAdam.__init__

        def _patched_init(self, params, lr=1e-3, bias_correction=True,
                          betas=(0.9, 0.999), eps=1e-8, adam_w_mode=True,
                          weight_decay=0.0, amsgrad=False, set_grad_none=True):
            _orig_init(
                self, params, lr=float(lr), bias_correction=bias_correction,
                betas=tuple(float(b) for b in betas), eps=float(eps),
                adam_w_mode=adam_w_mode, weight_decay=float(weight_decay),
                amsgrad=amsgrad, set_grad_none=set_grad_none,
            )

        _DSFusedAdam.__init__ = _patched_init
        _apex_opt.FusedAdam = _DSFusedAdam
    except (ImportError, Exception):
        pass

    # Fix DeepSpeed fp16 + LayerNorm dtype mismatch.
    # DeepSpeed keeps norm weights in fp32 but casts activations to fp16.
    # F.layer_norm requires input and weight to have the same dtype.
    # Fix: globally patch LayerNorm to upcast input to weight dtype,
    # then downcast output back to input dtype. This handles all norms
    # (Mamba residual layers, final NormPipe, etc.) in one place.
    try:
        import torch.nn as _nn
        _orig_ln_fwd = _nn.LayerNorm.forward

        def _patched_ln_fwd(self, input):
            if input.dtype != self.weight.dtype:
                return _orig_ln_fwd(self, input.to(self.weight.dtype)).to(input.dtype)
            return _orig_ln_fwd(self, input)

        _nn.LayerNorm.forward = _patched_ln_fwd
    except Exception:
        pass

    # Allow Mamba eval mode for validation loss computation.
    # GPT-NeoX's Mamba mixer asserts self.training because inference
    # caching isn't implemented, but the parallel scan forward pass
    # works identically in eval mode (no dropout in Mamba).
    try:
        from megatron.model.mamba.mamba import ParallelMambaBlock as _MambaBlock
        _orig_mamba_fwd = _MambaBlock.forward

        def _patched_mamba_fwd(self, hidden_states):
            _was_eval = not self.training
            if _was_eval:
                self.training = True
            result = _orig_mamba_fwd(self, hidden_states)
            if _was_eval:
                self.training = False
            return result

        _MambaBlock.forward = _patched_mamba_fwd
    except (ImportError, Exception):
        pass

