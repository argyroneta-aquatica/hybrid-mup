#!/bin/bash
#SBATCH --job-name=appB_max_stable_lr
#SBATCH --array=0-1364
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. B, maximum stable LR across unit interfaces, widths and schemes (tab:max_stable_lr).
# The serial block-wise (approx.) rows printed with eta_A = eta_base * N_u run as
# `run.py 1c --a-lr-mult N_u`, since `1b` now uses eta_A = eta_base / N_u.
# 1365 runs, one per array task:
#   0-104       scripts/phase1/run.py 1c: 105 listed runs  -> $RESULTS/appB_max_stable_lr_serial_alr_nu
#   105-524     scripts/phase1/run.py 1b: arch (4) x scheme (3) x width (5) x lr (7)  -> $RESULTS/appB_max_stable_lr_serial
#   525-1049    scripts/phase1/run_1d.py 1d-train: arch (5) x scheme (3) x width (5) x lr (7)  -> $RESULTS/appB_max_stable_lr_hybrid
#   1050-1189   scripts/phase1/run.py 1b: arch (4) x width (5) x lr (7)  -> $RESULTS/appB_max_stable_lr_serial_faithful
#   1190-1364   scripts/phase1/run_1d.py 1d-train: arch (5) x width (5) x lr (7)  -> $RESULTS/appB_max_stable_lr_hybrid_faithful
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 105 ]; then
    RUNS=(
        '--arch MM --width 1024 --lr 0.001 --seed 42 --a-lr-mult 2048'
        '--arch MM --width 1024 --lr 0.003 --seed 42 --a-lr-mult 2048'
        '--arch MM --width 1024 --lr 0.01 --seed 42 --a-lr-mult 2048'
        '--arch MM --width 1024 --lr 0.03 --seed 42 --a-lr-mult 2048'
        '--arch MM --width 1024 --lr 0.1 --seed 42 --a-lr-mult 2048'
        '--arch MM --width 1024 --lr 0.3 --seed 42 --a-lr-mult 2048'
        '--arch MM --width 1024 --lr 1.0 --seed 42 --a-lr-mult 2048'
        '--arch MM --width 128 --lr 0.001 --seed 42 --a-lr-mult 256'
        '--arch MM --width 128 --lr 0.003 --seed 42 --a-lr-mult 256'
        '--arch MM --width 128 --lr 0.01 --seed 42 --a-lr-mult 256'
        '--arch MM --width 128 --lr 0.03 --seed 42 --a-lr-mult 256'
        '--arch MM --width 128 --lr 0.1 --seed 42 --a-lr-mult 256'
        '--arch MM --width 128 --lr 0.3 --seed 42 --a-lr-mult 256'
        '--arch MM --width 128 --lr 1.0 --seed 42 --a-lr-mult 256'
        '--arch MM --width 2048 --lr 0.001 --seed 42 --a-lr-mult 4096'
        '--arch MM --width 2048 --lr 0.003 --seed 42 --a-lr-mult 4096'
        '--arch MM --width 2048 --lr 0.01 --seed 42 --a-lr-mult 4096'
        '--arch MM --width 2048 --lr 0.03 --seed 42 --a-lr-mult 4096'
        '--arch MM --width 2048 --lr 0.1 --seed 42 --a-lr-mult 4096'
        '--arch MM --width 2048 --lr 0.3 --seed 42 --a-lr-mult 4096'
        '--arch MM --width 2048 --lr 1.0 --seed 42 --a-lr-mult 4096'
        '--arch MM --width 256 --lr 0.001 --seed 42 --a-lr-mult 512'
        '--arch MM --width 256 --lr 0.003 --seed 42 --a-lr-mult 512'
        '--arch MM --width 256 --lr 0.01 --seed 42 --a-lr-mult 512'
        '--arch MM --width 256 --lr 0.03 --seed 42 --a-lr-mult 512'
        '--arch MM --width 256 --lr 0.1 --seed 42 --a-lr-mult 512'
        '--arch MM --width 256 --lr 0.3 --seed 42 --a-lr-mult 512'
        '--arch MM --width 256 --lr 1.0 --seed 42 --a-lr-mult 512'
        '--arch MM --width 512 --lr 0.001 --seed 42 --a-lr-mult 1024'
        '--arch MM --width 512 --lr 0.003 --seed 42 --a-lr-mult 1024'
        '--arch MM --width 512 --lr 0.01 --seed 42 --a-lr-mult 1024'
        '--arch MM --width 512 --lr 0.03 --seed 42 --a-lr-mult 1024'
        '--arch MM --width 512 --lr 0.1 --seed 42 --a-lr-mult 1024'
        '--arch MM --width 512 --lr 0.3 --seed 42 --a-lr-mult 1024'
        '--arch MM --width 512 --lr 1.0 --seed 42 --a-lr-mult 1024'
        '--arch MT --width 1024 --lr 0.001 --seed 42 --a-lr-mult 2048'
        '--arch MT --width 1024 --lr 0.003 --seed 42 --a-lr-mult 2048'
        '--arch MT --width 1024 --lr 0.01 --seed 42 --a-lr-mult 2048'
        '--arch MT --width 1024 --lr 0.03 --seed 42 --a-lr-mult 2048'
        '--arch MT --width 1024 --lr 0.1 --seed 42 --a-lr-mult 2048'
        '--arch MT --width 1024 --lr 0.3 --seed 42 --a-lr-mult 2048'
        '--arch MT --width 1024 --lr 1.0 --seed 42 --a-lr-mult 2048'
        '--arch MT --width 128 --lr 0.001 --seed 42 --a-lr-mult 256'
        '--arch MT --width 128 --lr 0.003 --seed 42 --a-lr-mult 256'
        '--arch MT --width 128 --lr 0.01 --seed 42 --a-lr-mult 256'
        '--arch MT --width 128 --lr 0.03 --seed 42 --a-lr-mult 256'
        '--arch MT --width 128 --lr 0.1 --seed 42 --a-lr-mult 256'
        '--arch MT --width 128 --lr 0.3 --seed 42 --a-lr-mult 256'
        '--arch MT --width 128 --lr 1.0 --seed 42 --a-lr-mult 256'
        '--arch MT --width 2048 --lr 0.001 --seed 42 --a-lr-mult 4096'
        '--arch MT --width 2048 --lr 0.003 --seed 42 --a-lr-mult 4096'
        '--arch MT --width 2048 --lr 0.01 --seed 42 --a-lr-mult 4096'
        '--arch MT --width 2048 --lr 0.03 --seed 42 --a-lr-mult 4096'
        '--arch MT --width 2048 --lr 0.1 --seed 42 --a-lr-mult 4096'
        '--arch MT --width 2048 --lr 0.3 --seed 42 --a-lr-mult 4096'
        '--arch MT --width 2048 --lr 1.0 --seed 42 --a-lr-mult 4096'
        '--arch MT --width 256 --lr 0.001 --seed 42 --a-lr-mult 512'
        '--arch MT --width 256 --lr 0.003 --seed 42 --a-lr-mult 512'
        '--arch MT --width 256 --lr 0.01 --seed 42 --a-lr-mult 512'
        '--arch MT --width 256 --lr 0.03 --seed 42 --a-lr-mult 512'
        '--arch MT --width 256 --lr 0.1 --seed 42 --a-lr-mult 512'
        '--arch MT --width 256 --lr 0.3 --seed 42 --a-lr-mult 512'
        '--arch MT --width 256 --lr 1.0 --seed 42 --a-lr-mult 512'
        '--arch MT --width 512 --lr 0.001 --seed 42 --a-lr-mult 1024'
        '--arch MT --width 512 --lr 0.003 --seed 42 --a-lr-mult 1024'
        '--arch MT --width 512 --lr 0.01 --seed 42 --a-lr-mult 1024'
        '--arch MT --width 512 --lr 0.03 --seed 42 --a-lr-mult 1024'
        '--arch MT --width 512 --lr 0.1 --seed 42 --a-lr-mult 1024'
        '--arch MT --width 512 --lr 0.3 --seed 42 --a-lr-mult 1024'
        '--arch MT --width 512 --lr 1.0 --seed 42 --a-lr-mult 1024'
        '--arch TM --width 1024 --lr 0.001 --seed 42 --a-lr-mult 2048'
        '--arch TM --width 1024 --lr 0.003 --seed 42 --a-lr-mult 2048'
        '--arch TM --width 1024 --lr 0.01 --seed 42 --a-lr-mult 2048'
        '--arch TM --width 1024 --lr 0.03 --seed 42 --a-lr-mult 2048'
        '--arch TM --width 1024 --lr 0.1 --seed 42 --a-lr-mult 2048'
        '--arch TM --width 1024 --lr 0.3 --seed 42 --a-lr-mult 2048'
        '--arch TM --width 1024 --lr 1.0 --seed 42 --a-lr-mult 2048'
        '--arch TM --width 128 --lr 0.001 --seed 42 --a-lr-mult 256'
        '--arch TM --width 128 --lr 0.003 --seed 42 --a-lr-mult 256'
        '--arch TM --width 128 --lr 0.01 --seed 42 --a-lr-mult 256'
        '--arch TM --width 128 --lr 0.03 --seed 42 --a-lr-mult 256'
        '--arch TM --width 128 --lr 0.1 --seed 42 --a-lr-mult 256'
        '--arch TM --width 128 --lr 0.3 --seed 42 --a-lr-mult 256'
        '--arch TM --width 128 --lr 1.0 --seed 42 --a-lr-mult 256'
        '--arch TM --width 2048 --lr 0.001 --seed 42 --a-lr-mult 4096'
        '--arch TM --width 2048 --lr 0.003 --seed 42 --a-lr-mult 4096'
        '--arch TM --width 2048 --lr 0.01 --seed 42 --a-lr-mult 4096'
        '--arch TM --width 2048 --lr 0.03 --seed 42 --a-lr-mult 4096'
        '--arch TM --width 2048 --lr 0.1 --seed 42 --a-lr-mult 4096'
        '--arch TM --width 2048 --lr 0.3 --seed 42 --a-lr-mult 4096'
        '--arch TM --width 2048 --lr 1.0 --seed 42 --a-lr-mult 4096'
        '--arch TM --width 256 --lr 0.001 --seed 42 --a-lr-mult 512'
        '--arch TM --width 256 --lr 0.003 --seed 42 --a-lr-mult 512'
        '--arch TM --width 256 --lr 0.01 --seed 42 --a-lr-mult 512'
        '--arch TM --width 256 --lr 0.03 --seed 42 --a-lr-mult 512'
        '--arch TM --width 256 --lr 0.1 --seed 42 --a-lr-mult 512'
        '--arch TM --width 256 --lr 0.3 --seed 42 --a-lr-mult 512'
        '--arch TM --width 256 --lr 1.0 --seed 42 --a-lr-mult 512'
        '--arch TM --width 512 --lr 0.001 --seed 42 --a-lr-mult 1024'
        '--arch TM --width 512 --lr 0.003 --seed 42 --a-lr-mult 1024'
        '--arch TM --width 512 --lr 0.01 --seed 42 --a-lr-mult 1024'
        '--arch TM --width 512 --lr 0.03 --seed 42 --a-lr-mult 1024'
        '--arch TM --width 512 --lr 0.1 --seed 42 --a-lr-mult 1024'
        '--arch TM --width 512 --lr 0.3 --seed 42 --a-lr-mult 1024'
        '--arch TM --width 512 --lr 1.0 --seed 42 --a-lr-mult 1024'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 0))]}"
    run scripts/phase1/run.py 1c "${ARGS[@]}" \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appB_max_stable_lr_serial_alr_nu"
elif [ "$IDX" -lt 525 ]; then
    i=$((IDX - 105))
    LRS=(0.001 0.003 0.01 0.03 0.1 0.3 1.0)
    WIDTHS=(128 256 512 1024 2048)
    SCHEMES=(mup_naive sp mup_blockwise)
    ARCHS=(MM MT TM TT)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    WIDTH=${WIDTHS[$((i % 5))]}; i=$((i / 5))
    SCHEME=${SCHEMES[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 4))]}
    run scripts/phase1/run.py 1b \
        --arch "$ARCH" --scheme "$SCHEME" --width "$WIDTH" --lr "$LR" --seed 42 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appB_max_stable_lr_serial"
elif [ "$IDX" -lt 1050 ]; then
    i=$((IDX - 525))
    LRS=(0.001 0.003 0.01 0.03 0.1 0.3 1.0)
    WIDTHS=(128 256 512 1024 2048)
    SCHEMES=(mup_blockwise mup_naive sp)
    ARCHS=(HH HM HT MH TH)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    WIDTH=${WIDTHS[$((i % 5))]}; i=$((i / 5))
    SCHEME=${SCHEMES[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 5))]}
    run scripts/phase1/run_1d.py 1d-train \
        --arch "$ARCH" --scheme "$SCHEME" --width "$WIDTH" --lr "$LR" --hybrid-mode parallel \
        --hybrid-merge add --seed 42 --data-dir "$DATA/wikitext2" \
        --output-dir "$RESULTS/appB_max_stable_lr_hybrid"
elif [ "$IDX" -lt 1190 ]; then
    i=$((IDX - 1050))
    LRS=(0.001 0.003 0.01 0.03 0.1 0.3 1.0)
    WIDTHS=(128 256 512 1024 2048)
    ARCHS=(MM MT TM TT)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    WIDTH=${WIDTHS[$((i % 5))]}; i=$((i / 5))
    ARCH=${ARCHS[$((i % 4))]}
    run scripts/phase1/run.py 1b \
        --arch "$ARCH" --scheme mup_blockwise_faithful --width "$WIDTH" --lr "$LR" --seed 42 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appB_max_stable_lr_serial_faithful"
elif [ "$IDX" -lt 1365 ]; then
    i=$((IDX - 1190))
    LRS=(0.001 0.003 0.01 0.03 0.1 0.3 1.0)
    WIDTHS=(128 256 512 1024 2048)
    ARCHS=(HH HM HT MH TH)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    WIDTH=${WIDTHS[$((i % 5))]}; i=$((i / 5))
    ARCH=${ARCHS[$((i % 5))]}
    run scripts/phase1/run_1d.py 1d-train \
        --arch "$ARCH" --scheme mup_blockwise_faithful --width "$WIDTH" --lr "$LR" --seed 42 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appB_max_stable_lr_hybrid_faithful"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
