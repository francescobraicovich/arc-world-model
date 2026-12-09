#!/bin/bash
# The search experiment and the geometry analysis for one finished run.
#   sbatch slurm/search/one_step_search.sh runs/post1/chain_seed0
#SBATCH --job-name=dreamer-search
#SBATCH --partition=short_gpuh200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
RUN=$1
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
python scripts/search/one_step_search.py "$RUN" --tasks 300
python scripts/world_model/analyse_geometry.py "$RUN"
