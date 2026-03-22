#!/bin/bash
#SBATCH --job-name=deepseek8b-lebel
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --qos=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=deepseek8b_lebel2023_%j.out
#SBATCH --error=deepseek8b_lebel2023_%j.err

# Run from bbscore_public root; set SCIKIT_LEARN_DATA if needed for LeBel2023 data
# Example: export SCIKIT_LEARN_DATA=/path/to/data

set -e
source "${HOME}/.bashrc"
conda activate bbscore

cd "${HOME}/bbscore_public"
python gpt2xl_lebel2023/run_deepseek8b_lebel2023_mean_pooling.py
