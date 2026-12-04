#!/bin/bash
#SBATCH --job-name=appA_faithful_prescription
#SBATCH --array=0-89
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. A, the SSM prescription of Vankadara et al.: pure-Mamba SGD runs and hybrids under AdamW
# (tab:vankadara_faithful_sanity, tab:vankadara_faithful_hybrid_adamw), and the pure-Mamba sweep at
# N_u = 16 N_x in App. A's text.
# 90 runs, one per array task:
#   0-11        scripts/phase3/run_sgd_check.py: width (2) x lr (6)  -> $RESULTS/appA_faithful_mamba_sgd
#   12-23       scripts/phase3/run_sgd_check.py: width (2) x lr (6)  -> $RESULTS/appA_faithful_mamba_sgd_sanity
#   24-32       scripts/phase3/run_3c.py: arch (3) x width (3)  -> $RESULTS/appA_faithful_hybrid_adamw
#   33-41       scripts/phase3/run_3c.py: arch (3) x width (3)  -> $RESULTS/appD_convergence
#   42-65       scripts/phase3/run_vankadara_fig3_exact.py: 24 listed runs  -> $RESULTS/appA_faithful_mamba_sgd_nu16nx
#   66-89       scripts/phase3/run_vankadara_fig3_exact.py: 24 listed runs  -> $RESULTS/appA_faithful_mamba_sgd_nu16nx
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 12 ]; then
    i=$IDX
    LRS=(0.3 1.0 3.0 10.0 30.0 100.0)
    WIDTHS=(128 1024)
    LR=${LRS[$((i % 6))]}; i=$((i / 6))
    WIDTH=${WIDTHS[$((i % 2))]}
    run scripts/phase3/run_sgd_check.py \
        --arch MM --width "$WIDTH" --scheme mup_naive --optimizer sgd_no_momentum --lr "$LR" \
        --max-steps 20000 --warmup-steps 1000 --no-grad-clip --data-dir "$DATA/wikitext103" \
        --output-dir "$RESULTS/appA_faithful_mamba_sgd"
elif [ "$IDX" -lt 24 ]; then
    i=$((IDX - 12))
    LRS=(0.3 1.0 3.0 10.0 30.0 100.0)
    WIDTHS=(128 1024)
    LR=${LRS[$((i % 6))]}; i=$((i / 6))
    WIDTH=${WIDTHS[$((i % 2))]}
    run scripts/phase3/run_sgd_check.py \
        --arch MM --width "$WIDTH" --scheme mup_blockwise --optimizer sgd_no_momentum --lr "$LR" \
        --max-steps 20000 --warmup-steps 1000 --no-grad-clip --vankadara-faithful --n-u-ref 512 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appA_faithful_mamba_sgd_sanity"
elif [ "$IDX" -lt 33 ]; then
    i=$((IDX - 24))
    WIDTHS=(256 512 1024)
    ARCHS=(HHHH MHMH MTMT)
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 3))]}
    run scripts/phase3/run_3c.py \
        --arch "$ARCH" --width "$WIDTH" --scheme mup_blockwise_faithful --lr 1.0 \
        --max-steps 20000 --warmup-steps 200 --seed 42 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appA_faithful_hybrid_adamw"
elif [ "$IDX" -lt 42 ]; then
    i=$((IDX - 33))
    WIDTHS=(256 512 1024)
    ARCHS=(HHHH MHMH MTMT)
    WIDTH=${WIDTHS[$((i % 3))]}; i=$((i / 3))
    ARCH=${ARCHS[$((i % 3))]}
    run scripts/phase3/run_3c.py \
        --arch "$ARCH" --width "$WIDTH" --scheme mup_naive --lr 1.0 --max-steps 20000 --seed 42 \
        --warmup-steps 200 --batch-size 64 --seq-len 128 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appD_convergence"
elif [ "$IDX" -lt 66 ]; then
    RUNS=(
        '--scheme mup_blockwise --vankadara-faithful --lr 0.3 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 1.0 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 10.0 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 100.0 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 3.0 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 30.0 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 0.3 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 1.0 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 10.0 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 100.0 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 3.0 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 30.0 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 0.3 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 1.0 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 10.0 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 100.0 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 3.0 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 30.0 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 0.3 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 1.0 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 10.0 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 100.0 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 3.0 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_blockwise --vankadara-faithful --lr 30.0 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 42))]}"
    run scripts/phase3/run_vankadara_fig3_exact.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appA_faithful_mamba_sgd_nu16nx"
elif [ "$IDX" -lt 90 ]; then
    RUNS=(
        '--scheme mup_naive --lr 0.3 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 1.0 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 10.0 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 100.0 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 3.0 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 30.0 --d-model 1024 --d-state 128 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 0.3 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 1.0 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 10.0 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 100.0 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 3.0 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 30.0 --d-model 128 --d-state 16 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 0.3 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 1.0 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 10.0 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 100.0 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 3.0 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 30.0 --d-model 256 --d-state 32 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 0.3 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 1.0 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 10.0 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 100.0 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 3.0 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
        '--scheme mup_naive --lr 30.0 --d-model 512 --d-state 64 --depth 3 --ssm-expand 2 --max-steps 20000 --warmup-steps 1000 --batch-size 64 --seq-len 128 --no-grad-clip'
    )
    read -ra ARGS <<< "${RUNS[$((IDX - 66))]}"
    run scripts/phase3/run_vankadara_fig3_exact.py "${ARGS[@]}" \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appA_faithful_mamba_sgd_nu16nx"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
