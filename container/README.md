# Containers

Two images reproduce the software environment the paper's numbers were computed in; a third
holds GPT-NeoX for the downstream table's baselines.

| Image | Recipe | Runs |
|---|---|---|
| `hybrid-mup` | `hybrid-mup.def` (Apptainer), `Dockerfile` | every training and measurement script, GLA included |
| `hybrid-mup-eval` | `hybrid-mup-eval.def`, `Dockerfile.eval` | `scripts/downstream_eval.py` (lm-evaluation-harness) |
| `hybrid-mup-baselines` | `baselines/hybrid-mup-baselines.def` (Apptainer) | the Pythia-410M and Mamba-370M baselines (`scripts/baselines/`) |

The eval image is a layer on the training image. It exists because lm-eval needs a newer
Hugging Face stack (transformers 5) than training used (transformers 4.57); the paper ran
the two in separate images for the same reason. The baselines image is another layer on the
training image; its recipe, and where it departs from the paper's baseline image, are
described in its own comments and in the top-level README's Baselines section.

## What is pinned

Both start from `nvcr.io/nvidia/pytorch:25.02-py3` (Ubuntu 24.04, Python 3.12, CUDA 12.8)
and replace its PyTorch:

| Package | Version | Note |
|---|---|---|
| torch | 2.9.1 (CUDA 12.8 wheel) | not the base image's 2.7; brings cuDNN 9.10.2 and NCCL 2.27.5 as wheels |
| triton | 3.5.1 | |
| mamba-ssm | 2.3.0 | fused selective scan, compiled against the torch above |
| causal-conv1d | 1.6.0 | fused causal convolution, compiled likewise |
| flash-linear-attention | 0.5.1 | GLA only |
| numpy / transformers | 2.2.6 / 4.57.6 | |
| lm_eval / transformers / datasets | 0.4.12 / 5.13.0 / 5.0.0 | eval image only |

`requirements.txt` and `requirements-eval.txt` list what the code imports. `constraints.txt`
and `constraints-eval.txt` pin everything else that gets installed to the version the paper's
images had; they were generated from those images' recorded package lists. Every package the
recipes install lands at the paper image's version. Two kinds of difference remain, neither
used by the code: the paper's images also carried an unrelated stack (vLLM, OpenRLHF, Ray and
their dependencies), left out here; and eleven packages that ship with the base image and that
nothing here asks for (cffi, dill, sympy, optree, ...) stay at the base image's versions, where
that stack had upgraded them.

The host needs an NVIDIA driver that supports CUDA 12.8 (R570 or newer).

## Build

From the repository root.

**Apptainer** (SLURM clusters). Building needs `--fakeroot`, network access to `nvcr.io`
and PyPI, and some tens of GB of temporary space; on a cluster, build in a batch job on a
compute node rather than on the login node.

```bash
apptainer build --fakeroot hybrid-mup.sif container/hybrid-mup.def
apptainer build --fakeroot hybrid-mup-eval.sif container/hybrid-mup-eval.def   # layers on ./hybrid-mup.sif
```

**Docker**

```bash
docker build -f container/Dockerfile -t hybrid-mup:latest .
docker build -f container/Dockerfile.eval -t hybrid-mup-eval:latest .
```

mamba-ssm and causal-conv1d compile from source unless a matching prebuilt wheel exists;
`MAX_JOBS` (default 8) bounds the compiler's parallelism and memory.

## Check

On a GPU node:

```bash
apptainer exec --nv hybrid-mup.sif python /opt/hybrid-mup/test_install.py
docker run --gpus all --rm hybrid-mup:latest python /opt/hybrid-mup/test_install.py
```

It checks the pinned versions, the imports, and that the CUDA selective scan runs and agrees
with the pure-PyTorch one. Without the kernels the model still runs, on a pure-PyTorch scan
that is much slower; a run's numbers are only comparable to the paper's with the kernels in.

## Run

Bind the repository and the data, and run from the repository root:

```bash
apptainer exec --nv --bind "$PWD" --pwd "$PWD" hybrid-mup.sif \
    python scripts/phase3/run_3c.py --arch MHMH --width 256 --scheme mup_naive \
    --lr 1.0 --max-steps 2000 --data-dir data/wikitext103

docker run --gpus all --rm -v "$PWD":/workspace -w /workspace --user "$(id -u):$(id -g)" \
    hybrid-mup:latest python scripts/phase3/run_3c.py --arch MHMH --width 256 \
    --scheme mup_naive --lr 1.0 --max-steps 2000 --data-dir data/wikitext103
```
