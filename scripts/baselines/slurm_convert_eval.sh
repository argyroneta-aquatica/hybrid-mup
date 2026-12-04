#!/bin/bash
#SBATCH --job-name=baseline-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=4:00:00
#SBATCH --output=logs/baseline_eval_%j.log
#SBATCH --error=logs/baseline_eval_%j.log
#
# Convert GPT-NeoX checkpoints to HuggingFace format and run lm-eval.
# Processes both Pythia-410M and Mamba-370M in sequence.
#
# Prerequisites:
#   - Both models trained to completion (global_step38000)
#   - hybrid-mup.sif, the training image (transformers 4.57.6, which has MambaConfig)
#
# Usage:
#   export CONTAINER_DIR=/path/to/images   # the directory holding the image
#   mkdir -p logs
#   sbatch scripts/baselines/slurm_convert_eval.sh
#
#   # Or run only one model:
#   sbatch scripts/baselines/slurm_convert_eval.sh pythia
#   sbatch scripts/baselines/slurm_convert_eval.sh mamba

set -euo pipefail

# The training image (transformers 4.57.6, has MambaConfig)
CONTAINER_IMAGE="${CONTAINER_IMAGE:-hybrid-mup.sif}"
if [ -z "${CONTAINER_DIR:-}" ]; then echo "ERROR: CONTAINER_DIR must be set."; exit 1; fi
CONTAINER="${CONTAINER_DIR}/${CONTAINER_IMAGE}"
if [ ! -f "$CONTAINER" ]; then echo "ERROR: Container not found at $CONTAINER"; exit 1; fi

WORKDIR="$(pwd)"

# HF cache
DATA_REAL=$(readlink -f "$HOME/data" 2>/dev/null || echo "$HOME/data")
HF_CACHE="${DATA_REAL}/cache/huggingface"
mkdir -p "$HF_CACHE/hub" "$HF_CACHE/datasets" logs results/baseline_evals

# Which models to process (default: both)
MODELS="${1:-both}"

APPTAINER="apptainer exec --nv \
    --bind $HF_CACHE:/data/huggingface \
    --bind $WORKDIR:$WORKDIR --pwd $WORKDIR \
    --env HF_HOME=/data/huggingface \
    --env TRANSFORMERS_CACHE=/data/huggingface/hub \
    $CONTAINER"

TASKS="hellaswag,piqa,winogrande,arc_easy,arc_challenge,lambada_openai"
TIMESTAMP=$(date +%Y-%m-%dT%H-%M-%S)

# ============================================================
# Step 1: Convert checkpoints to HuggingFace format
# ============================================================

if [ "$MODELS" = "both" ] || [ "$MODELS" = "pythia" ]; then
    echo "========================================"
    echo "Converting Pythia-410M to HuggingFace format"
    echo "========================================"

    $APPTAINER python scripts/convert_neox_to_hf.py \
        --checkpoint-dir results/fineweb_stage2/checkpoints/global_step38000 \
        --config configs/baselines/pythia_410m.yml \
        --output-dir results/fineweb_stage2/pythia_hf \
        --model-type pythia

    echo ""
fi

if [ "$MODELS" = "both" ] || [ "$MODELS" = "mamba" ]; then
    echo "========================================"
    echo "Converting Mamba-370M to HuggingFace format"
    echo "========================================"

    $APPTAINER python scripts/convert_neox_to_hf.py \
        --checkpoint-dir results/fineweb_stage2_mamba/checkpoints/global_step38000 \
        --config configs/baselines/mamba_370m.yml \
        --output-dir results/fineweb_stage2/mamba_hf \
        --model-type mamba

    echo ""
fi

# ============================================================
# Step 2: Run downstream evaluation (lm-eval-harness)
# ============================================================

# Install lm-eval if needed (pip in writable-tmpfs)
# Pinned to the version recorded in the paper's baseline eval outputs (lm_eval_version 0.4.11).
$APPTAINER pip install --quiet "lm-eval==0.4.11" 2>/dev/null || true

if [ "$MODELS" = "both" ] || [ "$MODELS" = "pythia" ]; then
    echo "========================================"
    echo "Evaluating Pythia-410M"
    echo "========================================"

    $APPTAINER python -m lm_eval \
        --model hf \
        --model_args pretrained=results/fineweb_stage2/pythia_hf,trust_remote_code=True \
        --tasks "$TASKS" \
        --batch_size 16 \
        --num_fewshot 0 \
        --output_path "results/baseline_evals/pythia-410m_5B_eval_${TIMESTAMP}.json"

    echo ""
fi

if [ "$MODELS" = "both" ] || [ "$MODELS" = "mamba" ]; then
    echo "========================================"
    echo "Evaluating Mamba-370M"
    echo "========================================"

    $APPTAINER python -m lm_eval \
        --model hf \
        --model_args pretrained=results/fineweb_stage2/mamba_hf,trust_remote_code=True \
        --tasks "$TASKS" \
        --batch_size 16 \
        --num_fewshot 0 \
        --output_path "results/baseline_evals/mamba-370m_5B_eval_${TIMESTAMP}.json"

    echo ""
fi

echo "========================================"
echo "All evaluations complete."
echo "Results in: results/baseline_evals/"
echo "========================================"
