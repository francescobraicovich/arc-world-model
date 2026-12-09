#!/bin/bash
#SBATCH --job-name=dreamer-irreducible
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32000
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
# The irreducible puzzle suite (scripts/puzzles/make_puzzle_suite_irreducible.py): 100 puzzles per hidden depth, filtered on three pairs.
#   sbatch slurm/puzzles/make_puzzle_suite_irreducible.sh 1,2     # one job per group of depths -> data/puzzle_suite_irreducible_depth<d>.pt
#   sbatch slurm/puzzles/make_puzzle_suite_irreducible.sh merge   # after all depths: the four suite files and data/puzzle_suite_irreducible.json

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$1" = merge ]; then
  python scripts/puzzles/make_puzzle_suite_irreducible.py merge
else
  python scripts/puzzles/make_puzzle_suite_irreducible.py generate --depths $1 --workers 16 --training-buffer data/rb_mixed100000010_default.pt
fi
