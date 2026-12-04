#!/bin/bash
#SBATCH --job-name=appC_chinchilla_1p24b_train
#SBATCH --array=0
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. C, MHMH at width 2048 (1.24B parameters) trained at the transferred LR to a Chinchilla-optimal
# 24.9B tokens: 190k steps of 4 GPUs x 4 sequences x 4 accumulation steps x 2048 tokens. Needs
# 80 GB or larger GPUs. Checkpoints every 2000 steps; resubmit after a time-out and the run resumes
# from the latest one (the paper's run took several submissions).
# Then evaluate with slurm/appC_chinchilla_1p24b_eval.sbatch.
source slurm/common.sh

run_torchrun 4 scripts/fineweb/train_stage2.py \
    --arch MHMH --width 2048 --depth 16 --scheme mup_naive --lr 1.0 \
    --seq-len 2048 --micro-batch 4 --grad-accum 4 --max-steps 190000 --warmup-steps 2000 \
    --save-interval 2000 --resume-from auto \
    --data-dir "$DATA/fineweb-edu-20B" --output-dir "$RESULTS/appC_chinchilla_1p24b"
