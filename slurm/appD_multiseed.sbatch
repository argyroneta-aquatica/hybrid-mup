#!/bin/bash
#SBATCH --job-name=appD_multiseed
#SBATCH --array=0-35
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. D, multi-seed validation (fig:multiseed).
# 36 runs, one per array task:
#   0-35        scripts/phase3/run_multiseed.py: arch (2) x width (2) x seed (3) x lr (3)  -> $RESULTS/appD_multiseed
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 36 ]; then
    i=$IDX
    LRS=(0.3 1.0 3.0)
    SEEDS=(42 123 456)
    WIDTHS=(256 1024)
    ARCHS=(HHHH MHMH)
    LR=${LRS[$((i % 3))]}; i=$((i / 3))
    SEED=${SEEDS[$((i % 3))]}; i=$((i / 3))
    WIDTH=${WIDTHS[$((i % 2))]}; i=$((i / 2))
    ARCH=${ARCHS[$((i % 2))]}
    run scripts/phase3/run_multiseed.py \
        --arch "$ARCH" --width "$WIDTH" --scheme mup_naive --lr "$LR" --seed "$SEED" \
        --max-steps 2000 --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appD_multiseed"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
