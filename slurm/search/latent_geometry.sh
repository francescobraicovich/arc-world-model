#!/bin/bash
# Geometry, simulation accuracy, basin test and loss slices of one trained network's action latent.
#   sbatch slurm/search/latent_geometry.sh runs/post2/chain_vae_seed0 [extra arguments for the script]
#SBATCH --job-name=dreamer-latent-geometry
#SBATCH --partition=medium_gpunew
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48000
#SBATCH --time=03:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
python scripts/search/latent_geometry.py "$@"
