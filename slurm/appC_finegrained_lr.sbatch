#!/bin/bash
#SBATCH --job-name=appC_finegrained_lr
#SBATCH --array=0-41
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, fine-grained LR grid around the optimum (tab:full_finegrained).
# 42 runs, one per array task:
#   0-23        scripts/phase3/run_3c.py: arch (2) x width (3) x lr (4)  -> $RESULTS/appC_finegrained_lr
#   24-41       scripts/phase3/run_3c.py: arch (2) x width (3) x lr (3)  -> $RESULTS/appD_convergence
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 24 ]; then
    i=$IDX
    LRS=(0.5 0.7 1.5 2.0)
    WIDTHS=(256 512 1024)
    ARCHS=(HHHH MHMH)
    LR=${LRS[$((i % 4))]}; i=$((i / 4))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 2))]}
    run scripts/phase3/run_3c.py \
        --arch "$ARCH" --width "$WIDTH" --scheme mup_naive --lr "$LR" --max-steps 2000 --seed 42 \
        --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appC_finegrained_lr"
elif [ "$IDX" -lt 42 ]; then
    i=$((IDX - 24))
    LRS=(0.3 1.0 3.0)
    WIDTHS=(256 512 1024)
    ARCHS=(HHHH MHMH)
    LR=${LRS[$((i % 3))]}; i=$((i / 3))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 2))]}
    run scripts/phase3/run_3c.py \
        --arch "$ARCH" --width "$WIDTH" --scheme mup_naive --lr "$LR" --max-steps 2000 --seed 42 \
        --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appD_convergence"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
