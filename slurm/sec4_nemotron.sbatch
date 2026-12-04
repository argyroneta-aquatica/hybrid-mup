#!/bin/bash
#SBATCH --job-name=sec4_nemotron
#SBATCH --array=0-35
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# §4, Nemotron-H with grouped-query attention (tab:nemotron; the GQA rows of tab:nemotron_mha_vs_gqa).
# 36 runs, one per array task:
#   0-35        scripts/nemotron/run.py: 36 listed runs  -> $RESULTS/sec4_nemotron_gqa
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 36 ]; then
    RUNS=(
        '--depth 16 --width 1024 --scheme mup_naive --lr 1.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 1024 --scheme mup_naive --lr 3.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 1024 --scheme mup_naive --lr 5.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 1024 --scheme sp --lr 0.001 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 1024 --scheme sp --lr 0.003 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 1024 --scheme sp --lr 0.01 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 256 --scheme mup_naive --lr 1.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 256 --scheme mup_naive --lr 3.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 256 --scheme mup_naive --lr 5.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 256 --scheme sp --lr 0.001 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 256 --scheme sp --lr 0.003 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 256 --scheme sp --lr 0.01 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 512 --scheme mup_naive --lr 1.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 512 --scheme mup_naive --lr 3.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 512 --scheme mup_naive --lr 5.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 512 --scheme sp --lr 0.001 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 512 --scheme sp --lr 0.003 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 16 --width 512 --scheme sp --lr 0.01 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 1024 --scheme mup_naive --lr 1.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 1024 --scheme mup_naive --lr 3.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 1024 --scheme mup_naive --lr 5.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 1024 --scheme sp --lr 0.001 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 1024 --scheme sp --lr 0.003 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 1024 --scheme sp --lr 0.01 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 256 --scheme mup_naive --lr 1.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 256 --scheme mup_naive --lr 3.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 256 --scheme mup_naive --lr 5.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 256 --scheme sp --lr 0.001 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 256 --scheme sp --lr 0.003 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 256 --scheme sp --lr 0.01 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 512 --scheme mup_naive --lr 1.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 512 --scheme mup_naive --lr 3.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 512 --scheme mup_naive --lr 5.0 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 512 --scheme sp --lr 0.001 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 512 --scheme sp --lr 0.003 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
        '--depth 32 --width 512 --scheme sp --lr 0.01 --gqa-ratio 4 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --eval-interval 500'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 0))]}"
    run scripts/nemotron/run.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/sec4_nemotron_gqa"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
