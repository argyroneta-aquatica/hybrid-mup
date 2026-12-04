#!/bin/bash
#SBATCH --job-name=appC_nemotron_mha
#SBATCH --array=0-59
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, Nemotron-H with multi-head attention (the MHA rows of tab:nemotron_mha_vs_gqa; the GQA rows
# are sec4_nemotron).
# 60 runs, one per array task:
#   0-35        scripts/nemotron/run.py: depth (2) x width (3) x lr (6)  -> $RESULTS/appC_nemotron_mha
#   36-59       scripts/nemotron/run.py: depth (2) x width (3) x lr (4)  -> $RESULTS/appC_nemotron_mha
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 36 ]; then
    i=$IDX
    LRS=(0.003 0.01 0.1 0.3 1.0 3.0)
    WIDTHS=(256 512 1024)
    DEPTHS=(16 32)
    LR=${LRS[$((i % 6))]}; i=$((i / 6))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    DEPTH=${DEPTHS[$((i % 2))]}
    run scripts/nemotron/run.py \
        --depth "$DEPTH" --width "$WIDTH" --scheme mup_naive --lr "$LR" --max-steps 2000 \
        --seed 42 --warmup-steps 100 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appC_nemotron_mha"
elif [ "$IDX" -lt 60 ]; then
    i=$((IDX - 36))
    LRS=(5.0 7.0 10.0 15.0)
    WIDTHS=(256 512 1024)
    DEPTHS=(16 32)
    LR=${LRS[$((i % 4))]}; i=$((i / 4))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    DEPTH=${DEPTHS[$((i % 2))]}
    run scripts/nemotron/run.py \
        --depth "$DEPTH" --width "$WIDTH" --scheme mup_naive --lr "$LR" --max-steps 2000 \
        --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appC_nemotron_mha"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
