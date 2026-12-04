#!/bin/bash
#SBATCH --job-name=appD_batchsize
#SBATCH --array=0-111
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. D, batch size {8, 16, 32, 64} (tab:batchsize). HHHH at width 1024 and batch 32 runs
# as 16 x 2 gradient-accumulation steps, as the paper's run did.
# 112 runs, one per array task:
#   0-76        scripts/phase3/run_3c.py: 77 listed runs  -> $RESULTS/appD_batchsize
#   77-83       scripts/phase3/run_3c.py: lr (7)  -> $RESULTS/appD_batchsize
#   84-99       scripts/phase3/run_3c.py: arch (2) x width (2) x lr (4)  -> $RESULTS/appC_finegrained_lr
#   100-111     scripts/phase3/run_3c.py: arch (2) x width (2) x lr (3)  -> $RESULTS/appD_convergence
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 77 ]; then
    RUNS=(
        '--arch HHHH --width 1024 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 1024 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch HHHH --width 256 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 16 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 32 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 0.3 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
        '--arch MHMH --width 256 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 8 --seq-len 128 --eval-interval 500'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 0))]}"
    run scripts/phase3/run_3c.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appD_batchsize"
elif [ "$IDX" -lt 84 ]; then
    i=$((IDX - 77))
    LRS=(0.3 0.5 0.7 1.0 1.5 2.0 3.0)
    LR=${LRS[$((i % 7))]}
    run scripts/phase3/run_3c.py \
        --arch HHHH --width 1024 --scheme mup_naive --lr "$LR" --max-steps 2000 --seed 42 \
        --warmup-steps 200 --batch-size 16 --grad-accum 2 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appD_batchsize"
elif [ "$IDX" -lt 100 ]; then
    i=$((IDX - 84))
    LRS=(0.5 0.7 1.5 2.0)
    WIDTHS=(256 1024)
    ARCHS=(HHHH MHMH)
    LR=${LRS[$((i % 4))]}; i=$((i / 4))
    WIDTH=${WIDTHS[$((i % 2))]}; i=$((i / 2))
    ARCH=${ARCHS[$((i % 2))]}
    run scripts/phase3/run_3c.py \
        --arch "$ARCH" --width "$WIDTH" --scheme mup_naive --lr "$LR" --max-steps 2000 --seed 42 \
        --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appC_finegrained_lr"
elif [ "$IDX" -lt 112 ]; then
    i=$((IDX - 100))
    LRS=(0.3 1.0 3.0)
    WIDTHS=(256 1024)
    ARCHS=(HHHH MHMH)
    LR=${LRS[$((i % 3))]}; i=$((i / 3))
    WIDTH=${WIDTHS[$((i % 2))]}; i=$((i / 2))
    ARCH=${ARCHS[$((i % 2))]}
    run scripts/phase3/run_3c.py \
        --arch "$ARCH" --width "$WIDTH" --scheme mup_naive --lr "$LR" --max-steps 2000 --seed 42 \
        --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appD_convergence"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
