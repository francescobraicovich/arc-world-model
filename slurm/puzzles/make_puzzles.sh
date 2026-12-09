#!/bin/bash
#SBATCH --job-name=dreamer-puzzleset
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32000
#SBATCH --time=04:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
# The fixed puzzle set (data/puzzles.pt) every search method is scored on.
#   sbatch slurm/puzzles/make_puzzles.sh

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
python scripts/puzzles/make_puzzles.py --depths 1,2,3,4,5,6,7,8 --count 20 --workers 16
