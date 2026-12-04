#!/bin/bash
#SBATCH --job-name=sec4_downstream_neox_eval
#SBATCH --array=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# §4, zero-shot evaluation of the model from slurm/sec4_downstream_neox_train.sbatch (tab:downstream),
# in the evaluation image: CONTAINER_EVAL=/path/to/hybrid-mup-eval.sif sbatch slurm/sec4_downstream_neox_eval.sbatch
source slurm/common.sh

run_eval scripts/downstream_eval.py \
    --checkpoint "$RESULTS/sec4_downstream/mhmh_neox/final.pt" \
    --tasks hellaswag,piqa,winogrande,arc_easy,arc_challenge,lambada_openai \
    --batch-size 16 --num-fewshot 0 \
    --output "$RESULTS/sec4_downstream/mhmh_neox/downstream_eval.json"
