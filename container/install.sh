#!/usr/bin/env bash
# Install hybrid-mup's Python stack on top of nvcr.io/nvidia/pytorch:25.02-py3, at the
# versions of the image the paper's numbers came from. hybrid-mup.def, the Dockerfile
# and the eval layers all call this, so they install the same thing.
#
#   install.sh REQUIREMENTS CONSTRAINTS [--with-mamba]
set -euo pipefail
REQ="${1:?requirements file}"
CON="${2:?constraints file}"
MAMBA="${3:-}"

# uv rather than pip: the NGC image pins its own torch through PIP_CONSTRAINT, which pip
# obeys and uv does not. The paper's image was installed with uv as well.
python -m pip install --no-cache-dir "uv==0.10.4"
UV=(uv pip install --system --break-system-packages --no-cache --link-mode=copy -c "$CON")

"${UV[@]}" -r "$REQ"

if [ "$MAMBA" = "--with-mamba" ]; then
    # The fused selective-scan and causal-conv1d kernels compile against the torch
    # installed above, hence no build isolation; causal-conv1d goes first because
    # mamba-ssm builds against it. Without them the code falls back to a pure-PyTorch
    # scan that is far slower; test_install.py checks the kernels are there.
    export MAX_JOBS="${MAX_JOBS:-8}"
    "${UV[@]}" --no-build-isolation "causal-conv1d==1.6.0"
    "${UV[@]}" --no-build-isolation "mamba-ssm==2.3.0"
fi

# Rebuild the linker cache. The NGC base ships one that lists
# /usr/local/cuda/compat/lib/libcuda.so.1, a directory that does not exist when the
# image runs under Apptainer; Triton (Mamba2's and GLA's kernels) trusts that cache
# entry, finds no file and stops with "libcuda.so cannot found". Rebuilt here, the
# cache has no libcuda entry and Triton falls back to LD_LIBRARY_PATH, where
# `apptainer --nv` and the NVIDIA container runtime put the host driver.
ldconfig

# Everything installed must be readable by whoever runs the image. A layer built with
# --fakeroot once left 55 of its packages (lm_eval, transformers, ...) at mode 0700,
# owned by root: the build's own import check ran as root and passed, while every user
# saw an empty namespace package. Normalise, then refuse to finish if anything is left.
SITE="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
chmod -R a+rX "$SITE" /opt/hybrid-mup
unreadable="$(find "$SITE" /opt/hybrid-mup ! -perm -o=r -print -quit)"
if [ -n "$unreadable" ]; then
    echo "ERROR: not world-readable after chmod: $unreadable" >&2
    exit 1
fi
