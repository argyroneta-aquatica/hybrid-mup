#!/bin/bash
#SBATCH --job-name=appD_tm_ratio
#SBATCH --array=0-251
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. D, parallel T:M ratio (fig:tm_ratio): six H-block layouts x 3 widths x {SP, naive muP}
# x 7 LRs. The uniform expand-2 runs are the MHMH runs of the hybrid width-transfer sweep.
# 252 runs, one per array task:
#   0-83        scripts/appendix_a/run.py arm1: expand (2) x width (3) x scheme (2) x lr (7)  -> $RESULTS/appD_tm_ratio
#   84-209      scripts/appendix_a/run.py arm2: pattern (3) x width (3) x scheme (2) x lr (7)  -> $RESULTS/appD_tm_ratio
#   210-251     scripts/phase3/run.py 3b: width (3) x scheme (2) x lr (7)  -> $RESULTS/sec4_width_transfer_hybrid
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 84 ]; then
    i=$IDX
    LRS=(0.003 0.01 0.03 0.1 0.3 1.0 3.0)
    SCHEMES=(mup_naive sp)
    WIDTHS=(256 512 1024)
    EXPANDS=(1 4)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    SCHEME=${SCHEMES[$((i % 2))]}; i=$((i / 2))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    EXPAND=${EXPANDS[$((i % 2))]}
    run scripts/appendix_a/run.py arm1 \
        --expand "$EXPAND" --width "$WIDTH" --scheme "$SCHEME" --lr "$LR" --seed 42 \
        --max-steps 2000 --warmup-steps 100 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appD_tm_ratio"
elif [ "$IDX" -lt 210 ]; then
    i=$((IDX - 84))
    LRS=(0.003 0.01 0.03 0.1 0.3 1.0 3.0)
    SCHEMES=(mup_naive sp)
    WIDTHS=(256 512 1024)
    PATTERNS=(alt reverse taper)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    SCHEME=${SCHEMES[$((i % 2))]}; i=$((i / 2))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    PATTERN=${PATTERNS[$((i % 3))]}
    run scripts/appendix_a/run.py arm2 \
        --pattern "$PATTERN" --width "$WIDTH" --scheme "$SCHEME" --lr "$LR" --seed 42 \
        --max-steps 2000 --warmup-steps 100 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appD_tm_ratio"
elif [ "$IDX" -lt 252 ]; then
    i=$((IDX - 210))
    LRS=(0.003 0.01 0.03 0.1 0.3 1.0 3.0)
    SCHEMES=(mup_naive sp)
    WIDTHS=(256 512 1024)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    SCHEME=${SCHEMES[$((i % 2))]}; i=$((i / 2))
    WIDTH=${WIDTHS[$((i % 3))]}
    run scripts/phase3/run.py 3b \
        --arch MHMH --width "$WIDTH" --scheme "$SCHEME" --lr "$LR" --seed 42 --max-steps 2000 \
        --warmup-steps 100 --batch-size 64 --seq-len 128 --data-dir "$DATA/wikitext2" \
        --output-dir "$RESULTS/sec4_width_transfer_hybrid"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
