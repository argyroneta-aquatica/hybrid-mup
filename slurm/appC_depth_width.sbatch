#!/bin/bash
#SBATCH --job-name=appC_depth_width
#SBATCH --array=0-53
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, joint depth x width grid (fig:depth_width, tab:full_depthwidth).
# 54 runs, one per array task:
#   0-53        scripts/phase3/run_3d.py: arch (2) x width (3) x depth (3) x lr (3)  -> $RESULTS/appC_depth_width
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 54 ]; then
    i=$IDX
    LRS=(0.3 1.0 3.0)
    DEPTHS=(8 16 32)
    WIDTHS=(256 512 1024)
    ARCHS=(HHHH MHMH)
    LR=${LRS[$((i % 3))]}; i=$((i / 3))
    DEPTH=${DEPTHS[$((i % 3))]}; i=$((i / 3))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 2))]}
    run scripts/phase3/run_3d.py \
        --arch "$ARCH" --width "$WIDTH" --depth "$DEPTH" --scheme mup_naive --lr "$LR" \
        --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 \
        --eval-interval 500 --data-dir "$DATA/wikitext103" \
        --output-dir "$RESULTS/appC_depth_width"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
