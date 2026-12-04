#!/bin/bash
#SBATCH --job-name=sec4_downstream_train
#SBATCH --array=0
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# §4, the MHMH model of tab:downstream: naive muP, width 1024, depth 16, trained on FineWeb-Edu for
# 38k steps of 2 GPUs x 4 sequences x 8 accumulation steps x 2048 tokens (5B tokens). Checkpoints
# every 2000 steps; resubmit after a time-out and the run resumes from the latest one.
# Then evaluate with slurm/sec4_downstream_eval.sbatch.
# Data: data/fineweb-edu-20B, from scripts/prepare_data.py --n-tokens 20000000000.
# The table's other rows (an MHMH, Pythia and Mamba trained with GPT-NeoX) are not in this repository.
source slurm/common.sh

run_torchrun 2 scripts/fineweb/train_stage2.py \
    --arch MHMH --width 1024 --depth 16 --scheme mup_naive --lr 1.0 \
    --seq-len 2048 --micro-batch 4 --grad-accum 8 --max-steps 38000 --warmup-steps 2000 --seed 42 \
    --log-interval 10 --eval-interval 500 --save-interval 2000 --resume-from auto \
    --data-dir "$DATA/fineweb-edu-20B" --output-dir "$RESULTS/sec4_downstream/mhmh_mup"
