#!/bin/bash
#SBATCH --job-name=appD_grad_clip
#SBATCH --array=0-23
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. D, gradient clipping: MHMH, naive muP, 2 widths x 3 LRs x clip {off, 0.5, 1, 5}.
# 24 runs, one per array task:
#   0-23        scripts/comments/grad_clip/run.py: width (2) x grad_clip (4) x lr (3)  -> $RESULTS/appD_grad_clip
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 24 ]; then
    i=$IDX
    LRS=(0.5 1.0 1.5)
    GRAD_CLIPS=(0 0.5 1.0 5.0)
    WIDTHS=(256 1024)
    LR=${LRS[$((i % 3))]}; i=$((i / 3))
    GRAD_CLIP=${GRAD_CLIPS[$((i % 4))]}; i=$((i / 4))
    WIDTH=${WIDTHS[$((i % 2))]}
    run scripts/comments/grad_clip/run.py \
        --arch MHMH --width "$WIDTH" --lr "$LR" --grad-clip "$GRAD_CLIP" --max-steps 2000 \
        --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appD_grad_clip"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
