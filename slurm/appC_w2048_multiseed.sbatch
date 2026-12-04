#!/bin/bash
#SBATCH --job-name=appC_w2048_multiseed
#SBATCH --array=0-23
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, MHMH at width 2048 (1.24B parameters), three seeds at 20k and 60k steps (tab:w2048_multiseed).
# Needs an 80 GB GPU.
# 24 runs, one per array task:
#   0-11        scripts/phase3/run_multiseed.py: seed (3) x lr (4)  -> $RESULTS/appC_w2048_multiseed_20k
#   12-23       scripts/phase3/run_multiseed.py: seed (3) x lr (4)  -> $RESULTS/appC_w2048_multiseed_60k
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 12 ]; then
    i=$IDX
    LRS=(0.7 1.0 1.5 2.0)
    SEEDS=(42 123 456)
    LR=${LRS[$((i % 4))]}; i=$((i / 4))
    SEED=${SEEDS[$((i % 3))]}
    run scripts/phase3/run_multiseed.py \
        --arch MHMH --width 2048 --scheme mup_naive --lr "$LR" --seed "$SEED" --max-steps 20000 \
        --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appC_w2048_multiseed_20k"
elif [ "$IDX" -lt 24 ]; then
    i=$((IDX - 12))
    LRS=(0.5 0.7 1.0 1.5)
    SEEDS=(42 123 456)
    LR=${LRS[$((i % 4))]}; i=$((i / 4))
    SEED=${SEEDS[$((i % 3))]}
    run scripts/phase3/run_multiseed.py \
        --arch MHMH --width 2048 --scheme mup_naive --lr "$LR" --seed "$SEED" --max-steps 60000 \
        --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 1000 \
        --out-suffix _st60000 --data-dir "$DATA/wikitext103" \
        --output-dir "$RESULTS/appC_w2048_multiseed_60k"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
