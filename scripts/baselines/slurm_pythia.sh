#!/bin/bash
#SBATCH --job-name=pythia-410m
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/pythia_410m_%j.log
#SBATCH --error=logs/pythia_410m_%j.log
#
# Pythia-410M baseline via GPT-NeoX (their original codebase).
# bf16, small_init + wang_init, DeepSpeed ZeRO-1.
# 38k steps on FineWeb-Edu 5B tokens, 2×GPU.
#
# Prerequisites:
#   - hybrid-mup-baselines.sif, built from container/baselines/hybrid-mup-baselines.def
#   - FineWeb-Edu data converted to Megatron format (sbatch scripts/baselines/slurm_convert_data.sh)
#
# Usage:
#   export CONTAINER_DIR=/path/to/images   # the directory holding the image
#   mkdir -p logs
#   sbatch scripts/baselines/slurm_pythia.sh

CONTAINER_IMAGE="${CONTAINER_IMAGE:-hybrid-mup-baselines.sif}"
if [ -z "$CONTAINER_DIR" ]; then echo "ERROR: CONTAINER_DIR must be set."; exit 1; fi
CONTAINER="${CONTAINER_DIR}/${CONTAINER_IMAGE}"
if [ ! -f "$CONTAINER" ]; then echo "ERROR: Container not found at $CONTAINER"; exit 1; fi

WORKDIR="$(pwd)"

# HF cache
DATA_REAL=$(readlink -f "$HOME/data")
HF_CACHE="$DATA_REAL/cache/huggingface"
mkdir -p "$HF_CACHE/hub" logs results/fineweb_stage2/checkpoints \
    results/fineweb_stage2/tensorboard results/fineweb_stage2/logs

echo "========================================"
echo "Pythia-410M via GPT-NeoX"
echo "  Container: $CONTAINER"
echo "  GPUs: 2"
echo "  Config: configs/baselines/pythia_410m.yml"
echo "  Data: data/fineweb-edu-neox-5B/megatron/"
echo "========================================"

apptainer exec --nv --writable-tmpfs \
    --bind "$HF_CACHE:/data/huggingface" \
    --bind "$WORKDIR:$WORKDIR" --pwd "$WORKDIR" \
    --env CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
    --env HF_HOME="/data/huggingface" \
    --env WANDB_MODE=disabled \
    --env TORCH_EXTENSIONS_DIR="/tmp/torch_extensions_${USER}" \
    --env MASTER_PORT="${MASTER_PORT:-29500}" \
    "$CONTAINER" \
    bash -c "export PYTHONPATH=$WORKDIR/scripts/baselines:\$PYTHONPATH && \
        python /opt/gpt-neox/deepy.py /opt/gpt-neox/train.py \
        $WORKDIR/configs/baselines/pythia_410m.yml \
        $WORKDIR/configs/baselines/local_setup.yml"

echo "Done: Pythia-410M (exit code: $?)"
