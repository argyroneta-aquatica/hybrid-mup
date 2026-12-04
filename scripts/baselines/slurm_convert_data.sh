#!/bin/bash
#SBATCH --job-name=convert-megatron
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --time=4:00:00
#SBATCH --output=logs/convert_megatron_%j.log
#SBATCH --error=logs/convert_megatron_%j.log
#
# Convert FineWeb-Edu .bin files to Megatron indexed format.
# No GPU needed. ~1-2 hours for 5B tokens.
#
# Prerequisites:
#   - hybrid-mup-baselines.sif (container/baselines/hybrid-mup-baselines.def) in $CONTAINER_DIR, or .venv available
#   - FineWeb-Edu tokenized data in data/fineweb-edu-neox-5B/
#
# Usage:
#   mkdir -p logs
#   sbatch scripts/baselines/slurm_convert_data.sh

CONTAINER_IMAGE="${CONTAINER_IMAGE:-hybrid-mup-baselines.sif}"
if [ -n "$CONTAINER_DIR" ] && [ -f "$CONTAINER_DIR/$CONTAINER_IMAGE" ]; then
    CONTAINER="$CONTAINER_DIR/$CONTAINER_IMAGE"
    RUN_CMD="apptainer exec --bind $(pwd):$(pwd) --pwd $(pwd) $CONTAINER python"
elif [ -f ".venv/bin/python" ]; then
    RUN_CMD=".venv/bin/python"
else
    RUN_CMD="python"
fi

mkdir -p data/fineweb-edu-neox-5B/megatron logs

echo "========================================"
echo "Converting FineWeb-Edu to Megatron format"
echo "  Runner: $RUN_CMD"
echo "========================================"

# Convert train
$RUN_CMD scripts/baselines/convert_to_megatron.py \
    --input data/fineweb-edu-neox-5B/train.bin \
    --output data/fineweb-edu-neox-5B/megatron/fineweb_text_document \
    --dtype uint16 \
    --eos-id 0

echo ""

# Convert val
$RUN_CMD scripts/baselines/convert_to_megatron.py \
    --input data/fineweb-edu-neox-5B/val.bin \
    --output data/fineweb-edu-neox-5B/megatron/fineweb_val_text_document \
    --dtype uint16 \
    --eos-id 0

echo ""
echo "Done (exit code: $?)"
echo "Output: data/fineweb-edu-neox-5B/megatron/"
