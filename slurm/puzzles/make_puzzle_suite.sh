#!/bin/bash
#SBATCH --job-name=dreamer-puzzlesuite
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32000
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
# The puzzle suite (data/puzzle_suite.pt, statistics in data/puzzle_suite.json): fresh start grids, hidden depths 1 to 6,
# 50 puzzles per depth, filtered exactly; counts start grids that occur in the 1M training buffer.
#   sbatch slurm/puzzles/make_puzzle_suite.sh

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/puzzles/make_puzzle_suite.py generate --workers 16 --training-buffer data/rb_mixed100000010_default.pt
