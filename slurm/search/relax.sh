#!/bin/bash
# Soft-action relax-and-round through one trained network (depth 1).
#   sbatch slurm/search/relax.sh runs/post1/chain_seed0 [soft|latent]
# soft: blend of real actions; latent: a free vector, decoded to its nearest real actions.
#SBATCH --job-name=dreamer-relax
#SBATCH --partition=gpuh200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --time=02:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
MODE=${2:-soft}
LR=$([ "$MODE" = latent ] && echo 0.05 || echo 0.3)
python scripts/search/relax_search.py "$1" --tasks 100 --restarts 8 --steps 150 --mode $MODE --lr $LR --out "$1/relax_${MODE}.json"
