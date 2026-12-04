#!/bin/bash
#SBATCH --job-name=appC_nemotron_long
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, the Nemotron-H reproduction of tab:nemotron (depth 16, GQA) trained at the transferred
# LR to about 20 tokens per parameter on FineWeb-Edu: width 256 (57M parameters, 140k steps,
# 1.15B tokens) and width 1024 (299M parameters, 733k steps, 6.0B tokens), batch 64 x 128 tokens.
# 2 runs, one per array task. Checkpoints every 25000 steps; resubmit after a time-out and the run
# resumes from the latest one (the paper's width-1024 run took several submissions).
# Data: data/fineweb-edu-20B, from scripts/prepare_data.py --n-tokens 20000000000.
source slurm/common.sh

if [ "$IDX" -lt 2 ]; then
    WIDTHS=(256 1024)
    STEPS=(140000 733000)
    WIDTH=${WIDTHS[$IDX]}
    OUT="$RESULTS/appC_nemotron_long/w$WIDTH"
    RESUME=()
    LATEST=$(ls -1v "$OUT"/checkpoints/step_*.pt 2>/dev/null | tail -1 || true)
    if [ -n "$LATEST" ]; then RESUME=(--resume-from "$LATEST"); fi
    run scripts/nemotron/run.py \
        --depth 16 --width "$WIDTH" --scheme mup_naive --lr 1.0 --gqa-ratio 4 \
        --max-steps "${STEPS[$IDX]}" --warmup-steps 2000 --batch-size 64 --seq-len 128 \
        --amp --amp-dtype bfloat16 --save-interval 25000 ${RESUME[@]+"${RESUME[@]}"} \
        --data-dir "$DATA/fineweb-edu-20B" --output-dir "$OUT"
else
    echo "no configuration for task $IDX" >&2; exit 1
fi
