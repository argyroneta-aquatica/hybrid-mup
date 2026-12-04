#!/bin/bash
#SBATCH --job-name=appE_coord_check
#SBATCH --array=0-11
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. E, coordinate checks: activation scale by width after 10 steps, five seeds
# (fig:coord_check_appendix*, tab:coord_check_spread). Width 2048 needs an 80 GB GPU.
# 12 runs, one per array task:
#   0-11        scripts/coord_check.py: 12 listed runs  -> $RESULTS/appE_coord_check
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 12 ]; then
    RUNS=(
        '--arch HHHH --scheme mup_naive --widths 128 256 512 1024 2048 --seeds 5'
        '--arch HHHH --scheme mup_blockwise --widths 128 256 512 1024 2048 --seeds 5'
        '--arch HHHH --scheme mup_blockwise_faithful --widths 128 256 512 1024 2048 --seeds 5'
        '--arch HHHH --scheme sp --widths 128 256 512 1024 2048 --seeds 5'
        '--arch MHMH --scheme mup_naive --widths 128 256 512 1024 2048 --seeds 5'
        '--arch MHMH --scheme mup_blockwise --widths 128 256 512 1024 2048 --seeds 5'
        '--arch MHMH --scheme mup_blockwise_faithful --widths 128 256 512 1024 2048 --seeds 5'
        '--arch MHMH --scheme sp --widths 128 256 512 1024 2048 --seeds 5'
        '--arch TT --scheme mup_naive --widths 128 256 512 1024 2048 --seeds 5'
        '--arch TT --scheme sp --widths 128 256 512 1024 2048 --seeds 5'
        '--arch GTGT --scheme mup_naive --widths 128 256 512 1024 2048 --seeds 5'
        '--arch GTGT --scheme sp --widths 128 256 512 1024 2048 --seeds 5'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 0))]}"
    run scripts/coord_check.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appE_coord_check"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
