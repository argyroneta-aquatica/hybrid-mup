#!/bin/bash
#SBATCH --job-name=appC_sp_fair
#SBATCH --array=0-19
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, SP at its own best settings, 20k steps (tab:full_sp_fair).
# 20 runs, one per array task:
#   0-19        scripts/phase3/run_3c.py: arch (2) x width (2) x lr (5)  -> $RESULTS/appC_sp_fair
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 20 ]; then
    i=$IDX
    LRS=(0.0003 0.001 0.003 0.01 0.03)
    WIDTHS=(256 1024)
    ARCHS=(MHMH MTMT)
    LR=${LRS[$((i % 5))]}; i=$((i / 5))
    WIDTH=${WIDTHS[$((i % 2))]}; i=$((i / 2))
    ARCH=${ARCHS[$((i % 2))]}
    run scripts/phase3/run_3c.py \
        --arch "$ARCH" --width "$WIDTH" --scheme sp --lr "$LR" --max-steps 20000 --seed 42 \
        --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appC_sp_fair"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
