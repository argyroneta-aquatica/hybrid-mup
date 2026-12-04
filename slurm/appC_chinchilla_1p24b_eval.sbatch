#!/bin/bash
#SBATCH --job-name=appC_chinchilla_1p24b_eval
#SBATCH --array=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, zero-shot evaluation of the 1.24B model's final checkpoint, in the evaluation image:
# CONTAINER_EVAL=/path/to/hybrid-mup-eval.sif sbatch slurm/appC_chinchilla_1p24b_eval.sbatch
source slurm/common.sh

run_eval scripts/downstream_eval.py \
    --checkpoint "$RESULTS/appC_chinchilla_1p24b/checkpoints/step_190000.pt" \
    --tasks hellaswag,piqa,winogrande,arc_easy,arc_challenge,lambada_openai \
    --batch-size 8 \
    --output "$RESULTS/appC_chinchilla_1p24b/downstream_step_190000.json"
