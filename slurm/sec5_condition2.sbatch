#!/bin/bash
#SBATCH --job-name=sec5_condition2
#SBATCH --array=0-35
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# §5, Condition-2 gap: per-component update balance across widths (tab:condition2_gap).
# 36 runs, one per array task:
#   0-17        scripts/measure_updates_joint.py: d_model (3) x seed (3) x optimizer (2)  -> $RESULTS/sec5_condition2
#   18-35       scripts/measure_updates_joint.py: d_model (3) x seed (3) x optimizer (2)  -> $RESULTS/sec5_condition2
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 18 ]; then
    i=$IDX
    OPTIMIZERS=(adamw sgd)
    SEEDS=(0 1 2)
    D_MODELS=(128 256 512)
    OPTIMIZER=${OPTIMIZERS[$((i % 2))]}; i=$((i / 2))
    SEED=${SEEDS[$((i % 3))]}; i=$((i / 3))
    D_MODEL=${D_MODELS[$((i % 3))]}
    run scripts/measure_updates_joint.py \
        --scheme mup_blockwise --vankadara-faithful --d-model "$D_MODEL" --ssm-expand 2 \
        --d-state 16 --seed "$SEED" --steps 200 --optimizer "$OPTIMIZER" --lr 1.0 --momentum 0.9 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/sec5_condition2"
elif [ "$IDX" -lt 36 ]; then
    i=$((IDX - 18))
    OPTIMIZERS=(adamw sgd)
    SEEDS=(0 1 2)
    D_MODELS=(128 256 512)
    OPTIMIZER=${OPTIMIZERS[$((i % 2))]}; i=$((i / 2))
    SEED=${SEEDS[$((i % 3))]}; i=$((i / 3))
    D_MODEL=${D_MODELS[$((i % 3))]}
    run scripts/measure_updates_joint.py \
        --scheme mup_naive --d-model "$D_MODEL" --ssm-expand 2 --d-state 16 --seed "$SEED" \
        --steps 200 --optimizer "$OPTIMIZER" --lr 1.0 --momentum 0.9 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/sec5_condition2"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
