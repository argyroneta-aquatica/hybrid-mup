#!/bin/bash
#SBATCH --job-name=appE_optimizer
#SBATCH --array=0-414
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# §5 and App. E, optimizer ablations: SGD vs AdamW with and without momentum (tab:optimizer_ablation,
# tab:full_optim_ablation, tab:full_sgd_vs_adamw, tab:2x2_matrix), AdamW without weight decay
# (tab:full_adam_nowd), AdamW epsilon (tab:adam_eps), Sophia and Muon (tab:sophia_muon), and SGD
# above eta=100 (tab:sgd_extended).
# 415 runs, one per array task:
#   0-55        scripts/phase3/run_sgd_check.py: 56 listed runs  -> $RESULTS/sec5_optimizer_ablation
#   56-111      scripts/phase3/run_sgd_check.py: arch (2) x width (2) x optimizer (2) x lr (7)  -> $RESULTS/sec5_optimizer_ablation
#   112-159     scripts/phase3/run_sgd_check.py: arch (2) x width (2) x optimizer (2) x lr (6)  -> $RESULTS/appE_sgd_vs_adamw
#   160-183     scripts/phase3/run_sgd_check.py: arch (2) x width (2) x lr (6)  -> $RESULTS/appE_sgd_blockwise
#   184-219     scripts/phase3/run_adam_nowd.py: arch (3) x width (2) x weight_decay (2) x lr (3)  -> $RESULTS/appE_adam_no_weight_decay
#   220-243     scripts/comments/adam_eps/run.py: width (2) x eps (4) x lr (3)  -> $RESULTS/appE_adam_eps
#   244-405     scripts/comments/optimizers/run.py: 162 listed runs  -> $RESULTS/appE_sophia_muon
#   406-409     scripts/phase3/run_sgd_check.py: lr (4)  -> $RESULTS/appE_sgd_highlr
#   410-414     scripts/phase3/run_sgd_check.py: 5 listed runs  -> $RESULTS/appE_sgd_highlr
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 56 ]; then
    RUNS=(
        '--arch HHHH --width 1024 --optimizer adam_no_momentum --lr 0.001 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer adam_no_momentum --lr 0.003 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer adam_no_momentum --lr 0.01 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer adam_no_momentum --lr 0.03 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer adam_no_momentum --lr 0.1 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer adam_no_momentum --lr 0.3 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer adam_no_momentum --lr 1.0 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer sgd_no_momentum --lr 0.001 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer sgd_no_momentum --lr 0.003 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer sgd_no_momentum --lr 0.01 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer sgd_no_momentum --lr 0.03 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer sgd_no_momentum --lr 0.1 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer sgd_no_momentum --lr 0.3 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 1024 --optimizer sgd_no_momentum --lr 1.0 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch HHHH --width 256 --optimizer adam_no_momentum --lr 0.001 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer adam_no_momentum --lr 0.003 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer adam_no_momentum --lr 0.01 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer adam_no_momentum --lr 0.03 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer adam_no_momentum --lr 0.1 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer adam_no_momentum --lr 0.3 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer adam_no_momentum --lr 1.0 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer sgd_no_momentum --lr 0.001 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer sgd_no_momentum --lr 0.003 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer sgd_no_momentum --lr 0.01 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer sgd_no_momentum --lr 0.03 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer sgd_no_momentum --lr 0.1 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer sgd_no_momentum --lr 0.3 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch HHHH --width 256 --optimizer sgd_no_momentum --lr 1.0 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer adam_no_momentum --lr 0.001 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer adam_no_momentum --lr 0.003 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer adam_no_momentum --lr 0.01 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer adam_no_momentum --lr 0.03 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer adam_no_momentum --lr 0.1 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer adam_no_momentum --lr 0.3 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer adam_no_momentum --lr 1.0 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer sgd_no_momentum --lr 0.001 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer sgd_no_momentum --lr 0.003 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer sgd_no_momentum --lr 0.01 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer sgd_no_momentum --lr 0.03 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer sgd_no_momentum --lr 0.1 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer sgd_no_momentum --lr 0.3 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 1024 --optimizer sgd_no_momentum --lr 1.0 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 16 --grad-accum-steps 4 --seq-len 128'
        '--arch MHMH --width 256 --optimizer adam_no_momentum --lr 0.001 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer adam_no_momentum --lr 0.003 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer adam_no_momentum --lr 0.01 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer adam_no_momentum --lr 0.03 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer adam_no_momentum --lr 0.1 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer adam_no_momentum --lr 0.3 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer adam_no_momentum --lr 1.0 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer sgd_no_momentum --lr 0.001 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer sgd_no_momentum --lr 0.003 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer sgd_no_momentum --lr 0.01 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer sgd_no_momentum --lr 0.03 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer sgd_no_momentum --lr 0.1 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer sgd_no_momentum --lr 0.3 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
        '--arch MHMH --width 256 --optimizer sgd_no_momentum --lr 1.0 --seed 42 --max-steps 2000 --warmup-steps 200 --batch-size 64 --grad-accum-steps 1 --seq-len 128'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 0))]}"
    run scripts/phase3/run_sgd_check.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/sec5_optimizer_ablation"
elif [ "$IDX" -lt 112 ]; then
    i=$((IDX - 56))
    LRS=(0.001 0.003 0.01 0.03 0.1 0.3 1.0)
    OPTIMIZERS=(adamw sgd)
    WIDTHS=(256 1024)
    ARCHS=(HHHH MHMH)
    LR=${LRS[$((i % 7))]}; i=$((i / 7))
    OPTIMIZER=${OPTIMIZERS[$((i % 2))]}; i=$((i / 2))
    WIDTH=${WIDTHS[$((i % 2))]}; i=$((i / 2))
    ARCH=${ARCHS[$((i % 2))]}
    run scripts/phase3/run_sgd_check.py \
        --arch "$ARCH" --width "$WIDTH" --optimizer "$OPTIMIZER" --lr "$LR" --seed 42 \
        --max-steps 2000 --warmup-steps 200 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/sec5_optimizer_ablation"
elif [ "$IDX" -lt 160 ]; then
    i=$((IDX - 112))
    LRS=(0.3 1.0 3.0 10.0 30.0 100.0)
    OPTIMIZERS=(adamw sgd)
    WIDTHS=(256 1024)
    ARCHS=(HHHH MHMH)
    LR=${LRS[$((i % 6))]}; i=$((i / 6))
    OPTIMIZER=${OPTIMIZERS[$((i % 2))]}; i=$((i / 2))
    WIDTH=${WIDTHS[$((i % 2))]}; i=$((i / 2))
    ARCH=${ARCHS[$((i % 2))]}
    run scripts/phase3/run_sgd_check.py \
        --arch "$ARCH" --width "$WIDTH" --optimizer "$OPTIMIZER" --lr "$LR" --seed 42 \
        --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appE_sgd_vs_adamw"
elif [ "$IDX" -lt 184 ]; then
    i=$((IDX - 160))
    LRS=(0.3 1.0 3.0 10.0 30.0 100.0)
    WIDTHS=(256 1024)
    ARCHS=(HHHH MHMH)
    LR=${LRS[$((i % 6))]}; i=$((i / 6))
    WIDTH=${WIDTHS[$((i % 2))]}; i=$((i / 2))
    ARCH=${ARCHS[$((i % 2))]}
    run scripts/phase3/run_sgd_check.py \
        --arch "$ARCH" --width "$WIDTH" --optimizer sgd --scheme mup_blockwise --lr "$LR" \
        --seed 42 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appE_sgd_blockwise"
elif [ "$IDX" -lt 220 ]; then
    i=$((IDX - 184))
    LRS=(0.3 1.0 3.0)
    WEIGHT_DECAYS=(0.0 0.1)
    WIDTHS=(256 1024)
    ARCHS=(HHHH MHMH MM)
    LR=${LRS[$((i % 3))]}; i=$((i / 3))
    WEIGHT_DECAY=${WEIGHT_DECAYS[$((i % 2))]}; i=$((i / 2))
    WIDTH=${WIDTHS[$((i % 2))]}; i=$((i / 2))
    ARCH=${ARCHS[$((i % 3))]}
    run scripts/phase3/run_adam_nowd.py \
        --arch "$ARCH" --width "$WIDTH" --lr "$LR" --weight-decay "$WEIGHT_DECAY" --seed 42 \
        --max-steps 2000 --data-dir "$DATA/wikitext103" \
        --output-dir "$RESULTS/appE_adam_no_weight_decay"
elif [ "$IDX" -lt 244 ]; then
    i=$((IDX - 220))
    LRS=(0.5 1.0 1.5)
    EPSS=(1e-10 1e-8 1e-6 1e-4)
    WIDTHS=(256 1024)
    LR=${LRS[$((i % 3))]}; i=$((i / 3))
    EPS=${EPSS[$((i % 4))]}; i=$((i / 4))
    WIDTH=${WIDTHS[$((i % 2))]}
    run scripts/comments/adam_eps/run.py \
        --arch MHMH --width "$WIDTH" --lr "$LR" --eps "$EPS" --max-steps 2000 --seed 42 \
        --warmup-steps 200 --batch-size 64 --seq-len 128 --data-dir "$DATA/wikitext103" \
        --output-dir "$RESULTS/appE_adam_eps"
elif [ "$IDX" -lt 406 ]; then
    RUNS=(
        '--arch HHHH --width 1024 --optimizer muon --lr 0.002 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.002 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.002 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.005 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.005 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.005 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.01 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.01 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.01 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.02 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.02 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.02 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.05 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.05 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.05 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer muon --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer sophia --lr 0.03 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer sophia --lr 0.03 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer sophia --lr 0.03 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer sophia --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer sophia --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer sophia --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer sophia --lr 0.3 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer sophia --lr 0.3 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 1024 --optimizer sophia --lr 0.3 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.002 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.002 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.002 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.005 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.005 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.005 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.01 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.01 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.01 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.02 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.02 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.02 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.05 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.05 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.05 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer muon --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer sophia --lr 0.03 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer sophia --lr 0.03 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer sophia --lr 0.03 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer sophia --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer sophia --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer sophia --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer sophia --lr 0.3 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer sophia --lr 0.3 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 256 --optimizer sophia --lr 0.3 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.002 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.002 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.002 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.005 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.005 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.005 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.01 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.01 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.01 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.02 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.02 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.02 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.05 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.05 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.05 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer muon --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer sophia --lr 0.03 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer sophia --lr 0.03 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer sophia --lr 0.03 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer sophia --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer sophia --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer sophia --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer sophia --lr 0.3 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer sophia --lr 0.3 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch HHHH --width 512 --optimizer sophia --lr 0.3 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.002 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.002 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.002 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.005 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.005 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.005 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.01 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.01 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.01 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.02 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.02 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.02 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.05 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.05 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.05 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer muon --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer sophia --lr 0.03 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer sophia --lr 0.03 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer sophia --lr 0.03 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer sophia --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer sophia --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer sophia --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer sophia --lr 0.3 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer sophia --lr 0.3 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 1024 --optimizer sophia --lr 0.3 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.002 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.002 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.002 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.005 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.005 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.005 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.01 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.01 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.01 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.02 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.02 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.02 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.05 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.05 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.05 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer muon --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer sophia --lr 0.03 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer sophia --lr 0.03 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer sophia --lr 0.03 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer sophia --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer sophia --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer sophia --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer sophia --lr 0.3 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer sophia --lr 0.3 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 256 --optimizer sophia --lr 0.3 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.002 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.002 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.002 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.005 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.005 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.005 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.01 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.01 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.01 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.02 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.02 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.02 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.05 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.05 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.05 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer muon --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer sophia --lr 0.03 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer sophia --lr 0.03 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer sophia --lr 0.03 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer sophia --lr 0.1 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer sophia --lr 0.1 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer sophia --lr 0.1 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer sophia --lr 0.3 --seed 42 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer sophia --lr 0.3 --seed 43 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
        '--arch MHMH --width 512 --optimizer sophia --lr 0.3 --seed 44 --max-steps 20000 --seq-len 128 --out-suffix _st20000'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 244))]}"
    run scripts/comments/optimizers/run.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appE_sophia_muon"
elif [ "$IDX" -lt 410 ]; then
    i=$((IDX - 406))
    LRS=(300.0 1000.0 3000.0 7000.0)
    LR=${LRS[$((i % 4))]}
    run scripts/phase3/run_sgd_check.py \
        --arch HHHH --width 1024 --optimizer sgd --lr "$LR" --seed 42 --max-steps 20000 \
        --warmup-steps 1000 --batch-size 16 --grad-accum-steps 4 --seq-len 128 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appE_sgd_highlr"
elif [ "$IDX" -lt 415 ]; then
    RUNS=(
        '--arch HHHH --width 256 --optimizer sgd --lr 1000.0 --seed 42 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128'
        '--arch HHHH --width 256 --optimizer sgd --lr 300.0 --seed 42 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128'
        '--arch HHHH --width 256 --optimizer sgd --lr 3000.0 --seed 42 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --optimizer sgd --lr 1000.0 --seed 42 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128'
        '--arch MHMH --width 256 --optimizer sgd --lr 300.0 --seed 42 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 410))]}"
    run scripts/phase3/run_sgd_check.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appE_sgd_highlr"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
