#!/bin/bash
#SBATCH --job-name=appC_mamba2
#SBATCH --array=0-23
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, Mamba-2 hybrids (tab:full_mamba2_naive, tab:full_mamba2_sp).
# 24 runs, one per array task:
#   0-23        scripts/exp023/run.py: 24 listed runs  -> $RESULTS/appC_mamba2
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 24 ]; then
    RUNS=(
        '--arch MHMH --width 1024 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 1024 --scheme mup_naive --lr 5.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 1024 --scheme sp --lr 0.0003 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 1024 --scheme sp --lr 0.001 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 1024 --scheme sp --lr 0.003 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 1024 --scheme sp --lr 0.01 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 1024 --scheme sp --lr 0.03 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme mup_naive --lr 0.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme mup_naive --lr 0.7 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme mup_naive --lr 1.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme mup_naive --lr 1.5 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme mup_naive --lr 2.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme mup_naive --lr 3.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme mup_naive --lr 5.0 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme sp --lr 0.0003 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme sp --lr 0.001 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme sp --lr 0.003 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme sp --lr 0.01 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --scheme sp --lr 0.03 --max-steps 2000 --seed 42 --warmup-steps 200 --batch-size 64 --seq-len 128'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 0))]}"
    run scripts/exp023/run.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appC_mamba2"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
