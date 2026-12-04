#!/bin/bash
#SBATCH --job-name=appC_depth_1p88b
#SBATCH --array=0-27
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, depth up to 1.88B parameters (tab:depth_1p88b).
# 28 runs, one per array task:
#   0-27        scripts/phase3/run_3c.py: depth (4) x lr (7)  -> $RESULTS/appC_depth_1p88b
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 28 ]; then
    i=$IDX
    LRS=(0.3 0.5 0.7 1.0 1.5 2.0 3.0)
    DEPTHS=(48 64 96 128)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    DEPTH=${DEPTHS[$((i % 4))]}
    run scripts/phase3/run_3c.py \
        --arch MHMH --width 1024 --depth "$DEPTH" --scheme mup_naive --lr "$LR" --max-steps 2000 \
        --warmup-steps 200 --seed 42 --batch-size 16 --grad-accum 4 --seq-len 128 \
        --eval-interval 500 --data-dir "$DATA/wikitext103" \
        --output-dir "$RESULTS/appC_depth_1p88b"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
