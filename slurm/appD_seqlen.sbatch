#!/bin/bash
#SBATCH --job-name=appD_seqlen
#SBATCH --array=0-89
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. D, sequence length 128 to 1024 (tab:seqlen) and 2048 (the sweep in App. D's text).
# 90 runs, one per array task:
#   0-89        scripts/phase3/run_3e.py: arch (3) x width (2) x seq_len (5) x lr (3)  -> $RESULTS/appD_seqlen
# Written by the authors' release tooling from the jobs that produced the paper's runs.
source slurm/common.sh

if [ "$IDX" -lt 90 ]; then
    i=$IDX
    LRS=(0.3 1.0 3.0)
    SEQ_LENS=(128 256 512 1024 2048)
    WIDTHS=(256 1024)
    ARCHS=(HHHH MHMH TT)
    LR=${LRS[$((i % 3))]}; i=$((i / 3))
    SEQ_LEN=${SEQ_LENS[$((i % 5))]}; i=$((i / 5))
    WIDTH=${WIDTHS[$((i % 2))]}; i=$((i / 2))
    ARCH=${ARCHS[$((i % 3))]}
    run scripts/phase3/run_3e.py \
        --arch "$ARCH" --width "$WIDTH" --scheme mup_naive --lr "$LR" --seq-len "$SEQ_LEN" \
        --max-steps 2000 --seed 42 --warmup-steps 200 --eval-interval 500 \
        --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appD_seqlen"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
