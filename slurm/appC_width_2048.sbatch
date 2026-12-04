#!/bin/bash
#SBATCH --job-name=appC_width_2048
#SBATCH --array=0-19
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, width 2048 (8x scaling; tab:full_w2048_naive, tab:full_w2048_sp).
# Width 2048 needs an 80 GB GPU.
# 20 runs, one per array task:
#   0-9         scripts/phase3/run_3c.py: 10 listed runs  -> $RESULTS/appC_width_2048
#   10-19       scripts/phase3/run_3c.py: 10 listed runs  -> $RESULTS/appC_width_2048
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 10 ]; then
    RUNS=(
        '--arch HHHH --width 2048 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --grad-accum 4 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 2048 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --grad-accum 4 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 2048 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --grad-accum 4 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 2048 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --grad-accum 4 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 2048 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --grad-accum 4 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 2048 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --grad-accum 4 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 2048 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --grad-accum 4 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 2048 --scheme sp --lr 0.001 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --grad-accum 4 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 2048 --scheme sp --lr 0.003 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --grad-accum 4 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 2048 --scheme sp --lr 0.01 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --grad-accum 4 --seq-len 128 --eval-interval 500'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 0))]}"
    run scripts/phase3/run_3c.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appC_width_2048"
elif [ "$IDX" -lt 20 ]; then
    RUNS=(
        '--arch MHMH --width 2048 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 2048 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 2048 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 2048 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 2048 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 2048 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 2048 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 2048 --scheme sp --lr 0.001 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 2048 --scheme sp --lr 0.003 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 2048 --scheme sp --lr 0.01 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 10))]}"
    run scripts/phase3/run_3c.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appC_width_2048"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
