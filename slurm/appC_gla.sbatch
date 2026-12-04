#!/bin/bash
#SBATCH --job-name=appC_gla
#SBATCH --array=0-8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, GLA-Transformer hybrid (GTGT) width transfer (tab:gla).
# 9 runs, one per array task:
#   0-8         scripts/phase3/run_3c.py: width (3) x lr (3)  -> $RESULTS/appC_gla
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 9 ]; then
    i=$IDX
    LRS=(0.3 1.0 3.0)
    WIDTHS=(256 512 1024)
    LR=${LRS[$((i % 3))]}; i=$((i / 3))
    WIDTH=${WIDTHS[$((i % 3))]}
    run scripts/phase3/run_3c.py \
        --arch GTGT --width "$WIDTH" --scheme mup_naive --lr "$LR" --max-steps 20000 --seed 42 \
        --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appC_gla"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
