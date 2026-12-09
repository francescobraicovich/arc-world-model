#!/bin/bash
# Mixture-fidelity test of one trained network's action space.
#   sbatch slurm/search/smoothness.sh runs/post1/chain_seed0
#SBATCH --job-name=dreamer-smooth
#SBATCH --partition=gpuh200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --time=01:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
python scripts/search/smoothness.py "$1" --cases 300
