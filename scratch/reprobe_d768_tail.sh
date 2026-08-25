#!/bin/bash
#SBATCH --account=mutationalscanning
#SBATCH --partition=gpu-short
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --time=02:00:00
#SBATCH --job-name=reprobe_d768_tail
#SBATCH --output=/faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation/scratch/reprobe_d768_tail_%j.out

# Patch the d768 probe-curve tail (steps 3,940,000 - 5,700,000; ~177 milestones).
# Incremental: appends only steps missing from probe_history_val1.csv, flushed per
# row, so a 2h timeout loses nothing. Resubmit until the startup line reports
# "0 to process" (expect ~3 submissions). See plan step E.2.

set -euo pipefail
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation
source .venv/bin/activate

python -m scripts.ft_eval reprobe \
    --exp_dir scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long
