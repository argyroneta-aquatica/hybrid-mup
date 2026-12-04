#!/bin/bash
#SBATCH --job-name=sec4_downstream_neox_train
#SBATCH --array=0
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# §4, the MHMH-NeoX model of tab:downstream: the MHMH of sec4_downstream_train.sbatch trained on the
# same 5B FineWeb-Edu tokens as the Pythia and Mamba baselines, tokenized with their GPT-NeoX
# tokenizer, so the three compare on one vocabulary. Checkpoints every 2000 steps; resubmit after a
# time-out and the run resumes from the latest one. Then slurm/sec4_downstream_neox_eval.sbatch.
# Data: python scripts/fineweb/prepare_data_neox.py --n-tokens 5000000000 --output-dir data/fineweb-edu-neox-5B
source slurm/common.sh

run_torchrun 2 scripts/fineweb/train_stage2.py \
    --arch MHMH --width 1024 --depth 16 --scheme mup_naive --lr 1.0 \
    --seq-len 2048 --micro-batch 4 --grad-accum 8 --max-steps 38000 --warmup-steps 2000 --seed 42 \
    --log-interval 10 --eval-interval 500 --save-interval 2000 --resume-from auto \
    --data-dir "$DATA/fineweb-edu-neox-5B" --output-dir "$RESULTS/sec4_downstream/mhmh_neox"
