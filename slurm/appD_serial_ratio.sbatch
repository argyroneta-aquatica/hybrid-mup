#!/bin/bash
#SBATCH --job-name=appD_serial_ratio
#SBATCH --array=0-503
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. D, serial T:M ratio including the Jamba layout (tab:serial_ratio, tab:serial_ratio_loss).
# 504 runs, one per array task:
#   0-188       scripts/phase3/run.py 3a: arch (3) x width (3) x scheme (3) x lr (7)  -> $RESULTS/sec4_width_transfer_serial
#   189-314     scripts/comments/serial_ratio/run.py: 126 listed runs  -> $RESULTS/appD_serial_ratio
#   315-377     scripts/phase3/run.py 3a: width (3) x scheme (3) x lr (7)  -> $RESULTS/appD_serial_ratio_jamba
#   378-440     scripts/phase3/run.py 3a: arch (3) x width (3) x lr (7)  -> $RESULTS/sec4_width_transfer_serial_faithful
#   441-482     scripts/comments/serial_ratio/run.py: 42 listed runs  -> $RESULTS/appD_serial_ratio_faithful
#   483-503     scripts/phase3/run.py 3a: width (3) x lr (7)  -> $RESULTS/appD_serial_ratio_jamba_faithful
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 189 ]; then
    i=$IDX
    LRS=(0.003 0.01 0.03 0.1 0.3 1.0 3.0)
    SCHEMES=(mup_blockwise mup_naive sp)
    WIDTHS=(256 512 1024)
    ARCHS=(MM MTMT TT)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    SCHEME=${SCHEMES[$((i % 3))]}; i=$((i / 3))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 3))]}
    run scripts/phase3/run.py 3a \
        --arch "$ARCH" --width "$WIDTH" --scheme "$SCHEME" --lr "$LR" --seed 42 --max-steps 2000 \
        --warmup-steps 100 --batch-size 64 --seq-len 128 --data-dir "$DATA/wikitext2" \
        --output-dir "$RESULTS/sec4_width_transfer_serial"
elif [ "$IDX" -lt 315 ]; then
    RUNS=(
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_naive --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_naive --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_naive --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_naive --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_naive --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_naive --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_naive --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme sp --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme sp --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme sp --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme sp --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme sp --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme sp --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme sp --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_naive --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_naive --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_naive --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_naive --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_naive --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_naive --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_naive --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme sp --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme sp --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme sp --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme sp --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme sp --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme sp --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme sp --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_naive --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_naive --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_naive --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_naive --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_naive --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_naive --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_naive --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme sp --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme sp --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme sp --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme sp --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme sp --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme sp --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme sp --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_naive --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_naive --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_naive --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_naive --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_naive --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_naive --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_naive --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme sp --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme sp --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme sp --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme sp --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme sp --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme sp --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme sp --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_naive --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_naive --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_naive --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_naive --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_naive --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_naive --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_naive --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme sp --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme sp --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme sp --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme sp --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme sp --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme sp --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme sp --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_naive --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_naive --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_naive --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_naive --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_naive --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_naive --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_naive --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme sp --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme sp --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme sp --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme sp --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme sp --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme sp --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme sp --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 189))]}"
    run scripts/comments/serial_ratio/run.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appD_serial_ratio"
elif [ "$IDX" -lt 378 ]; then
    i=$((IDX - 315))
    LRS=(0.003 0.01 0.03 0.1 0.3 1.0 3.0)
    SCHEMES=(mup_blockwise mup_naive sp)
    WIDTHS=(256 512 1024)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    SCHEME=${SCHEMES[$((i % 3))]}; i=$((i / 3))
    WIDTH=${WIDTHS[$((i % 3))]}
    run scripts/phase3/run.py 3a \
        --arch JAMBA --width "$WIDTH" --scheme "$SCHEME" --lr "$LR" --seed 42 --max-steps 2000 \
        --warmup-steps 100 --batch-size 64 --seq-len 128 --data-dir "$DATA/wikitext2" \
        --output-dir "$RESULTS/appD_serial_ratio_jamba"
elif [ "$IDX" -lt 441 ]; then
    i=$((IDX - 378))
    LRS=(0.003 0.01 0.03 0.1 0.3 1.0 3.0)
    WIDTHS=(256 512 1024)
    ARCHS=(MM MTMT TT)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 3))]}
    run scripts/phase3/run.py 3a \
        --arch "$ARCH" --width "$WIDTH" --scheme mup_blockwise_faithful --lr "$LR" \
        --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/sec4_width_transfer_serial_faithful"
elif [ "$IDX" -lt 483 ]; then
    RUNS=(
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise_faithful --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise_faithful --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise_faithful --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise_faithful --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise_faithful --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise_faithful --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 1024 --scheme mup_blockwise_faithful --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise_faithful --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise_faithful --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise_faithful --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise_faithful --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise_faithful --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise_faithful --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 256 --scheme mup_blockwise_faithful --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise_faithful --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise_faithful --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise_faithful --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise_faithful --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise_faithful --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise_faithful --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M1T3 --layer-pattern MTTTMTTTMTTTMTTT --width 512 --scheme mup_blockwise_faithful --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise_faithful --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise_faithful --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise_faithful --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise_faithful --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise_faithful --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise_faithful --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 1024 --scheme mup_blockwise_faithful --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise_faithful --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise_faithful --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise_faithful --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise_faithful --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise_faithful --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise_faithful --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 256 --scheme mup_blockwise_faithful --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise_faithful --lr 0.003 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise_faithful --lr 0.01 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise_faithful --lr 0.03 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise_faithful --lr 0.1 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise_faithful --lr 0.3 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise_faithful --lr 1.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
        '--pattern-name M3T1 --layer-pattern MMMTMMMTMMMTMMMT --width 512 --scheme mup_blockwise_faithful --lr 3.0 --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 441))]}"
    run scripts/comments/serial_ratio/run.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appD_serial_ratio_faithful"
elif [ "$IDX" -lt 504 ]; then
    i=$((IDX - 483))
    LRS=(0.003 0.01 0.03 0.1 0.3 1.0 3.0)
    WIDTHS=(256 512 1024)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    WIDTH=${WIDTHS[$((i % 3))]}
    run scripts/phase3/run.py 3a \
        --arch JAMBA --width "$WIDTH" --scheme mup_blockwise_faithful --lr "$LR" \
        --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appD_serial_ratio_jamba_faithful"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
