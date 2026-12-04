#!/bin/bash
#SBATCH --job-name=appC_fineweb
#SBATCH --array=0-131
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, FineWeb-Edu width transfer, 500M tokens (tab:fineweb, fig:fineweb).
# 132 runs, one per array task:
#   0-131       scripts/fineweb/run.py: arch (3) x width (2) x scheme (2) x lr (11)  -> $RESULTS/appC_fineweb
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 132 ]; then
    i=$IDX
    LRS=(0.0001 0.0003 0.001 0.003 0.01 0.03 0.1 0.3 1.0 3.0 10.0)
    SCHEMES=(mup_naive sp)
    WIDTHS=(256 1024)
    ARCHS=(HHHH MHMH MTMT)
    LR=${LRS[$((i % 11))]}; i=$((i / 11))
    SCHEME=${SCHEMES[$((i % 2))]}; i=$((i / 2))
    WIDTH=${WIDTHS[$((i % 2))]}; i=$((i / 2))
    ARCH=${ARCHS[$((i % 3))]}
    run scripts/fineweb/run.py \
        --arch "$ARCH" --width "$WIDTH" --scheme "$SCHEME" --lr "$LR" --max-steps 20000 \
        --seed 42 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/fineweb-edu-500M" --output-dir "$RESULTS/appC_fineweb"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
