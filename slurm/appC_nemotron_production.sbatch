#!/bin/bash
#SBATCH --job-name=appC_nemotron_production
#SBATCH --array=0-14
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, Nemotron-H with four dimensions of the released Nemotron-H-8B configuration (MLP ratio
# 5.25, SSM state 128, 8 Mamba-2 groups, attention head dimension 128; tab:nemotron_production),
# width and depth kept at our scale: naive muP, depth 16, widths 512 to 2048, 20k steps on WikiText-103.
# 15 runs, one per array task:
#   0-14        scripts/nemotron/run.py: width (3) x lr (5)  -> $RESULTS/appC_nemotron_production
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 15 ]; then
    i=$IDX
    LRS=(0.3 1.0 3.0 5.0 10.0)
    WIDTHS=(512 1024 2048)
    LR=${LRS[$((i % 5))]}; i=$((i / 5))
    WIDTH=${WIDTHS[$((i % 3))]}
    run scripts/nemotron/run.py \
        --depth 16 --width "$WIDTH" --scheme mup_naive --lr "$LR" --gqa-ratio 4 --faithful \
        --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appC_nemotron_production"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
