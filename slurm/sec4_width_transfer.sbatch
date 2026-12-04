#!/bin/bash
#SBATCH --job-name=sec4_width_transfer
#SBATCH --array=0-647
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# §4, width transfer on WikiText-2 (tab:width_transfer): serial (3a) and hybrid (3b) architectures,
# SP, naive muP and both block-wise variants, plus SP's sweep below the main LR grid.
# 648 runs, one per array task:
#   0-188       scripts/phase3/run.py 3a: arch (3) x width (3) x scheme (3) x lr (7)  -> $RESULTS/sec4_width_transfer_serial
#   189-440     scripts/phase3/run.py 3b: arch (4) x width (3) x scheme (3) x lr (7)  -> $RESULTS/sec4_width_transfer_hybrid
#   441-503     scripts/phase3/run.py 3a: arch (3) x width (3) x lr (7)  -> $RESULTS/sec4_width_transfer_serial_faithful
#   504-566     scripts/phase3/run.py 3b: arch (3) x width (3) x lr (7)  -> $RESULTS/sec4_width_transfer_hybrid_faithful
#   567-587     scripts/phase3/run.py 3b: width (3) x lr (7)  -> $RESULTS/sec4_width_transfer_hybrid_faithful
#   588-623     scripts/phase3/run.py 3b: arch (3) x width (3) x lr (4)  -> $RESULTS/sec4_width_transfer_sp_lowlr
#   624-635     scripts/phase3/run.py 3a: width (3) x lr (4)  -> $RESULTS/sec4_width_transfer_sp_lowlr
#   636-647     scripts/phase3/run.py 3b: width (3) x lr (4)  -> $RESULTS/sec4_width_transfer_hmhm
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
elif [ "$IDX" -lt 441 ]; then
    i=$((IDX - 189))
    LRS=(0.003 0.01 0.03 0.1 0.3 1.0 3.0)
    SCHEMES=(mup_blockwise mup_naive sp)
    WIDTHS=(256 512 1024)
    ARCHS=(HHHH HMHM HTHT MHMH)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    SCHEME=${SCHEMES[$((i % 3))]}; i=$((i / 3))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 4))]}
    run scripts/phase3/run.py 3b \
        --arch "$ARCH" --width "$WIDTH" --scheme "$SCHEME" --lr "$LR" --seed 42 --max-steps 2000 \
        --warmup-steps 100 --batch-size 64 --seq-len 128 --data-dir "$DATA/wikitext2" \
        --output-dir "$RESULTS/sec4_width_transfer_hybrid"
elif [ "$IDX" -lt 504 ]; then
    i=$((IDX - 441))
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
elif [ "$IDX" -lt 567 ]; then
    i=$((IDX - 504))
    LRS=(0.003 0.01 0.03 0.1 0.3 1.0 3.0)
    WIDTHS=(256 512 1024)
    ARCHS=(HHHH HTHT MHMH)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 3))]}
    run scripts/phase3/run.py 3b \
        --arch "$ARCH" --width "$WIDTH" --scheme mup_blockwise_faithful --lr "$LR" \
        --max-steps 2000 --warmup-steps 100 --seed 42 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/sec4_width_transfer_hybrid_faithful"
elif [ "$IDX" -lt 588 ]; then
    i=$((IDX - 567))
    LRS=(0.003 0.01 0.03 0.1 0.3 1.0 3.0)
    WIDTHS=(256 512 1024)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    WIDTH=${WIDTHS[$((i % 3))]}
    run scripts/phase3/run.py 3b \
        --arch HMHM --width "$WIDTH" --scheme mup_blockwise_faithful --lr "$LR" --max-steps 2000 \
        --warmup-steps 100 --batch-size 64 --seq-len 128 --seed 42 --data-dir "$DATA/wikitext2" \
        --output-dir "$RESULTS/sec4_width_transfer_hybrid_faithful"
elif [ "$IDX" -lt 624 ]; then
    i=$((IDX - 588))
    LRS=(0.00003 0.0001 0.0003 0.001)
    WIDTHS=(256 512 1024)
    ARCHS=(HHHH HTHT MHMH)
    LR=${LRS[$((i % 4))]}; i=$((i / 4))
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 3))]}
    run scripts/phase3/run.py 3b \
        --arch "$ARCH" --width "$WIDTH" --scheme sp --lr "$LR" --max-steps 2000 \
        --warmup-steps 100 --batch-size 64 --seq-len 128 --data-dir "$DATA/wikitext2" \
        --output-dir "$RESULTS/sec4_width_transfer_sp_lowlr"
elif [ "$IDX" -lt 636 ]; then
    i=$((IDX - 624))
    LRS=(0.00003 0.0001 0.0003 0.001)
    WIDTHS=(256 512 1024)
    LR=${LRS[$((i % 4))]}; i=$((i / 4))
    WIDTH=${WIDTHS[$((i % 3))]}
    run scripts/phase3/run.py 3a \
        --arch TT --width "$WIDTH" --scheme sp --lr "$LR" --max-steps 2000 --warmup-steps 100 \
        --batch-size 64 --seq-len 128 --data-dir "$DATA/wikitext2" \
        --output-dir "$RESULTS/sec4_width_transfer_sp_lowlr"
elif [ "$IDX" -lt 648 ]; then
    i=$((IDX - 636))
    LRS=(0.00003 0.0001 0.0003 0.001)
    WIDTHS=(256 512 1024)
    LR=${LRS[$((i % 4))]}; i=$((i / 4))
    WIDTH=${WIDTHS[$((i % 3))]}
    run scripts/phase3/run.py 3b \
        --arch HMHM --width "$WIDTH" --scheme sp --lr "$LR" --max-steps 2000 --warmup-steps 100 \
        --batch-size 64 --seq-len 128 --data-dir "$DATA/wikitext2" \
        --output-dir "$RESULTS/sec4_width_transfer_hmhm"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
