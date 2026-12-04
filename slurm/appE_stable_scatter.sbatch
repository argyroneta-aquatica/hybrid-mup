#!/bin/bash
#SBATCH --job-name=appE_stable_scatter
#SBATCH --array=0-107
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. E, stable-window scatter of the gradient fit's residuals (fig:stable_scatter_appendix):
# MHMH naive muP, 200 steps, 3 widths x 3 expands x 4 state sizes x 3 seeds.
# 108 runs, one per array task:
#   0-107       scripts/measure_gradients_joint.py: d_model (3) x ssm_expand (3) x d_state (4) x seed (3)  -> $RESULTS/appE_stable_scatter
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 108 ]; then
    i=$IDX
    SEEDS=(0 1 2)
    D_STATES=(8 16 32 64)
    SSM_EXPANDS=(1 2 4)
    D_MODELS=(128 256 512)
    SEED=${SEEDS[$((i % 3))]}; i=$((i / 3))
    D_STATE=${D_STATES[$((i % 4))]}; i=$((i / 4))
    SSM_EXPAND=${SSM_EXPANDS[$((i % 3))]}; i=$((i / 3))
    D_MODEL=${D_MODELS[$((i % 3))]}
    run scripts/measure_gradients_joint.py \
        --scheme mup_naive --d-model "$D_MODEL" --ssm-expand "$SSM_EXPAND" --d-state "$D_STATE" \
        --seed "$SEED" --steps 200 --data-dir "$DATA/wikitext103" \
        --output-dir "$RESULTS/appE_stable_scatter"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
