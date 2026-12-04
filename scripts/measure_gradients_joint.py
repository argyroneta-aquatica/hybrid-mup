"""Deprecated: use ``scripts/measure.py joint-sweep`` instead.

This wrapper translates the old CLI to the unified entry point so existing
SLURM / Docker scripts keep working without changes.

The old usage:
    python scripts/measure_gradients_joint.py --d-model 256 --ssm-expand 2 ...
becomes:
    python scripts/measure.py joint-sweep --d-model 256 --ssm-expand 2 ...
(quantity defaults to 'grad', which is the legacy behaviour.)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.measure import main  # noqa: E402

if __name__ == "__main__":
    main(["joint-sweep", *sys.argv[1:]])
