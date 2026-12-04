#!/bin/bash
#SBATCH --job-name=appE_gradient_norm_init
#SBATCH --array=0-14
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. E, gradient norm at initialization across widths (tab:gradient_norm_init).
# 15 runs, one per array task:
#   0-14        scripts/phase1/run.py 1a: scheme (3) x width (5)  -> $RESULTS/appE_gradient_norm_init
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 15 ]; then
    i=$IDX
    WIDTHS=(128 256 512 1024 2048)
    SCHEMES=(mup_blockwise mup_naive sp)
    WIDTH=${WIDTHS[$((i % 5))]}; i=$((i / 5))
    SCHEME=${SCHEMES[$((i % 3))]}
    run scripts/phase1/run.py 1a \
        --arch MT --scheme "$SCHEME" --width "$WIDTH" --seed 42 \
        --output-dir "$RESULTS/appE_gradient_norm_init"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
