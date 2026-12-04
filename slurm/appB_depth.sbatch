#!/bin/bash
#SBATCH --job-name=appB_depth
#SBATCH --array=0-1247
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. B, depth 4 to 32 across serial and hybrid architectures (fig:phase2_depth_scaling).
# 1248 runs, one per array task:
#   0-287       scripts/phase2/run.py 2a-train: arch (4) x depth (4) x scheme (3) x lr (6)  -> $RESULTS/appB_depth_serial
#   288-575     scripts/phase2/run.py 2b-train: arch (4) x depth (4) x scheme (3) x lr (6)  -> $RESULTS/appB_depth_hybrid
#   576-895     scripts/phase2/run_2a_highlr.py: arch (8) x depth (4) x scheme (2) x lr (5)  -> $RESULTS/appB_depth_highlr
#   896-991     scripts/phase2/run.py 2a-train: arch (4) x depth (4) x lr (6)  -> $RESULTS/appB_depth_serial_faithful
#   992-1087    scripts/phase2/run.py 2b-train: arch (4) x depth (4) x lr (6)  -> $RESULTS/appB_depth_hybrid_faithful
#   1088-1247   scripts/phase2/run_2a_highlr.py: arch (8) x depth (4) x lr (5)  -> $RESULTS/appB_depth_highlr_faithful
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 288 ]; then
    i=$IDX
    LRS=(0.001 0.003 0.01 0.03 0.1 0.3)
    SCHEMES=(mup_blockwise mup_naive sp)
    DEPTHS=(4 8 16 32)
    ARCHS=(MM MTMT TMTM TT)
    LR=${LRS[$((i % 6))]}; i=$((i / 6))
    SCHEME=${SCHEMES[$((i % 3))]}; i=$((i / 3))
    DEPTH=${DEPTHS[$((i % 4))]}; i=$((i / 4))
    ARCH=${ARCHS[$((i % 4))]}
    run scripts/phase2/run.py 2a-train \
        --arch "$ARCH" --depth "$DEPTH" --scheme "$SCHEME" --width 512 --lr "$LR" --seed 42 \
        --max-steps 2000 --warmup-steps 100 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appB_depth_serial"
elif [ "$IDX" -lt 576 ]; then
    i=$((IDX - 288))
    LRS=(0.001 0.003 0.01 0.03 0.1 0.3)
    SCHEMES=(mup_blockwise mup_naive sp)
    DEPTHS=(4 8 16 32)
    ARCHS=(HHHH HTHT MHMH THTH)
    LR=${LRS[$((i % 6))]}; i=$((i / 6))
    SCHEME=${SCHEMES[$((i % 3))]}; i=$((i / 3))
    DEPTH=${DEPTHS[$((i % 4))]}; i=$((i / 4))
    ARCH=${ARCHS[$((i % 4))]}
    run scripts/phase2/run.py 2b-train \
        --arch "$ARCH" --depth "$DEPTH" --scheme "$SCHEME" --width 512 --lr "$LR" --seed 42 \
        --max-steps 2000 --warmup-steps 100 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appB_depth_hybrid"
elif [ "$IDX" -lt 896 ]; then
    i=$((IDX - 576))
    LRS=(0.3 1.0 3.0 10.0 30.0)
    SCHEMES=(mup_blockwise mup_naive)
    DEPTHS=(4 8 16 32)
    ARCHS=(HHHH HTHT MHMH MM MTMT THTH TMTM TT)
    LR=${LRS[$((i % 5))]}; i=$((i / 5))
    SCHEME=${SCHEMES[$((i % 2))]}; i=$((i / 2))
    DEPTH=${DEPTHS[$((i % 4))]}; i=$((i / 4))
    ARCH=${ARCHS[$((i % 8))]}
    run scripts/phase2/run_2a_highlr.py \
        --arch "$ARCH" --depth "$DEPTH" --scheme "$SCHEME" --lr "$LR" --width 512 --seed 42 \
        --max-steps 2000 --warmup-steps 100 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appB_depth_highlr"
elif [ "$IDX" -lt 992 ]; then
    i=$((IDX - 896))
    LRS=(0.001 0.003 0.01 0.03 0.1 0.3)
    DEPTHS=(4 8 16 32)
    ARCHS=(MM MTMT TMTM TT)
    LR=${LRS[$((i % 6))]}; i=$((i / 6))
    DEPTH=${DEPTHS[$((i % 4))]}; i=$((i / 4))
    ARCH=${ARCHS[$((i % 4))]}
    run scripts/phase2/run.py 2a-train \
        --arch "$ARCH" --depth "$DEPTH" --scheme mup_blockwise_faithful --lr "$LR" --seed 42 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appB_depth_serial_faithful"
elif [ "$IDX" -lt 1088 ]; then
    i=$((IDX - 992))
    LRS=(0.001 0.003 0.01 0.03 0.1 0.3)
    DEPTHS=(4 8 16 32)
    ARCHS=(HHHH HTHT MHMH THTH)
    LR=${LRS[$((i % 6))]}; i=$((i / 6))
    DEPTH=${DEPTHS[$((i % 4))]}; i=$((i / 4))
    ARCH=${ARCHS[$((i % 4))]}
    run scripts/phase2/run.py 2b-train \
        --arch "$ARCH" --depth "$DEPTH" --scheme mup_blockwise_faithful --lr "$LR" --seed 42 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appB_depth_hybrid_faithful"
elif [ "$IDX" -lt 1248 ]; then
    i=$((IDX - 1088))
    LRS=(0.3 1.0 3.0 10.0 30.0)
    DEPTHS=(4 8 16 32)
    ARCHS=(HHHH HTHT MHMH MM MTMT THTH TMTM TT)
    LR=${LRS[$((i % 5))]}; i=$((i / 5))
    DEPTH=${DEPTHS[$((i % 4))]}; i=$((i / 4))
    ARCH=${ARCHS[$((i % 8))]}
    run scripts/phase2/run_2a_highlr.py \
        --arch "$ARCH" --depth "$DEPTH" --scheme mup_blockwise_faithful --lr "$LR" --width 512 \
        --seed 42 --max-steps 2000 --warmup-steps 100 --batch-size 64 --seq-len 128 \
        --data-dir "$DATA/wikitext2" --output-dir "$RESULTS/appB_depth_highlr_faithful"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
