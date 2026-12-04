# Sourced by every slurm/*.sbatch. Submit from the repository root:
#
#   sbatch slurm/appD_grad_clip.sbatch
#
# CONTAINER       the training image (default: hybrid-mup.sif, where container/README.md builds it)
# CONTAINER_EVAL  the evaluation image, for the *_eval scripts (default: hybrid-mup-eval.sif)
# DATA            directory holding wikitext2/, wikitext103/, fineweb-edu-500M/ (default: data)
# RESULTS         where result JSONs go, one subdirectory per experiment (default: results)
#
# Each array task runs one configuration. Runners skip a configuration whose result file
# already exists, so scripts that share runs can be submitted in any order without
# recomputing them. Outside SLURM, set SLURM_ARRAY_TASK_ID yourself:
#   for i in $(seq 0 23); do SLURM_ARRAY_TASK_ID=$i bash slurm/appD_grad_clip.sbatch; done
set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?submit with sbatch (the script sets --array) or set SLURM_ARRAY_TASK_ID}"
CONTAINER="${CONTAINER:-hybrid-mup.sif}"
CONTAINER_EVAL="${CONTAINER_EVAL:-hybrid-mup-eval.sif}"
DATA="${DATA:-data}"
RESULTS="${RESULTS:-results}"
IDX=$SLURM_ARRAY_TASK_ID
mkdir -p logs "$RESULTS"

# DATA and RESULTS may live outside the repository, so each is bound on its own, and so is the
# target of every directory symlink in DATA (a corpus prepared elsewhere), which would dangle
# otherwise.
BINDS=(--bind "$PWD" --bind "$(readlink -f "$RESULTS")")
DATA_BINDS=(--bind "$(readlink -f "$DATA")")
for d in "$DATA"/*; do
    if [ -L "$d" ] && [ -d "$d" ]; then DATA_BINDS+=(--bind "$(readlink -f "$d")"); fi
done

# Triton, PyTorch's compiler, Hugging Face and tiktoken keep caches under HOME or /tmp, which
# some clusters do not let a container write; unless set, they go to .cache/ in the repository.
# Hugging Face's goes there even when your shell sets HF_HOME: a cluster's shared cache holds
# other users' files, which the evaluation's dataset downloads cannot write into. Its more
# specific variables are cleared for the same reason, so every Hugging Face path in the image
# follows that one directory. Each cache directory is created and bound, so it exists inside
# the image too.
HF_REPO_CACHE="$PWD/.cache/huggingface"
if [ -n "${HF_HOME:-}" ] && [ "$HF_HOME" != "$HF_REPO_CACHE" ]; then
    echo "Hugging Face cache: $HF_REPO_CACHE (HF_HOME=$HF_HOME from your shell is not used)" >&2
fi
unset HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_DATASETS_CACHE TRANSFORMERS_CACHE HF_ASSETS_CACHE
for kv in "TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/.cache/triton}" \
          "TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PWD/.cache/torchinductor}" \
          "HF_HOME=$HF_REPO_CACHE" \
          "TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$PWD/.cache/tiktoken}"; do
    mkdir -p "${kv#*=}"
    export "APPTAINERENV_$kv"
    BINDS+=(--bind "$(readlink -f "${kv#*=}")")
done

need_image() {  # need_image <image> <variable>: stop, saying what to do, if the image is missing
    if [[ "$1" != *://* && ! -e "$1" ]]; then
        echo "No image at $1: build it (container/README.md) or set $2 to its path." >&2
        exit 1
    fi
}

run() {  # run <script> <args...>: the runner inside the image, from the repository root
    need_image "$CONTAINER" CONTAINER
    echo "[task $IDX] $*"
    apptainer exec --nv "${BINDS[@]}" "${DATA_BINDS[@]}" --pwd "$PWD" "$CONTAINER" \
        python -W ignore::FutureWarning -W ignore::UserWarning "$@"
}

run_torchrun() {  # run_torchrun <gpus> <script> <args...>: one data-parallel run over <gpus> GPUs
    local n=$1; shift
    need_image "$CONTAINER" CONTAINER
    echo "[task $IDX] torchrun x$n $*"
    apptainer exec --nv "${BINDS[@]}" "${DATA_BINDS[@]}" --pwd "$PWD" "$CONTAINER" \
        torchrun --standalone --nproc_per_node="$n" "$@"
}

run_eval() {  # run_eval <script> <args...>: in the evaluation image (lm-evaluation-harness)
    need_image "$CONTAINER_EVAL" CONTAINER_EVAL
    echo "[task $IDX] $*"
    apptainer exec --nv "${BINDS[@]}" --pwd "$PWD" "$CONTAINER_EVAL" \
        python -W ignore::FutureWarning -W ignore::UserWarning "$@"
}
