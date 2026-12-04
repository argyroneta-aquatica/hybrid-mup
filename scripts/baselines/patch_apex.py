"""Monkey-patch apex.optimizers.FusedAdam with DeepSpeed's FusedAdam.

The baseline image has apex installed but its CUDA extensions
are not compiled, causing 'apex.optimizers.FusedAdam requires cuda extensions'.
DeepSpeed's FusedAdam is functionally equivalent and works.

Usage: Import this before any GPT-NeoX code:
    import patch_apex  # noqa: F401
    # ... then run training as normal
"""
try:
    from deepspeed.ops.adam import FusedAdam as DSFusedAdam
    import apex.optimizers
    apex.optimizers.FusedAdam = DSFusedAdam
except ImportError:
    pass
