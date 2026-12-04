#!/bin/bash
#SBATCH --job-name=appE_gradient_rms
#SBATCH --array=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.log
#
# App. E, per-component gradient RMS over the first 10 steps, three seeds (fig:appendix_gradient_rms).
# One run writes one file, gradient_measurements.json, holding every (arch, scheme, width).
source slurm/common.sh

run scripts/measure.py arch-sweep \
    --archs HHHH MHMH MM --schemes mup_naive sp --widths 128 256 512 1024 \
    --steps 10 --seeds 3 \
    --data-dir "$DATA/wikitext103" --output-dir "$RESULTS/appE_gradient_rms"
