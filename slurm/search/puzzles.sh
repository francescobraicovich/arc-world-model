#!/bin/bash
#SBATCH --job-name=dreamer-puzzles
#SBATCH --partition=gpuh200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
# Multi-step puzzles on data/puzzles.pt (scripts/puzzles/make_puzzles.py).
#   sbatch slurm/search/puzzles.sh baselines                    # breadth-first and best-first (CPU)
#   sbatch slurm/search/puzzles.sh exact 1,2,3,4,5              # beam over all 2,484 actions, exact children (CPU)
#   sbatch slurm/search/puzzles.sh random                       # beam over 64 random actions per step (CPU)
#   sbatch slurm/search/puzzles.sh runs/post1/chain_seed0 beam  # network-simulated beam
#   sbatch slurm/search/puzzles.sh runs/post1/chain_seed0 latent_beam  # up to 64 actions proposed by gradient search
# Results: runs/post2/puzzles_<name>.json, or <run>/puzzles_<methods>.json.

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
case "$1" in
  baselines)
    python scripts/search/puzzle_search.py --methods bfs,best --depths 1,2,3,4,5,6 --puzzles 20 --budget 1000000 \
      --out runs/post2/puzzles_baselines.json ;;
  exact)
    DEPTHS=${2:-1,2,3,4,5,6,7,8}
    python scripts/search/puzzle_search.py --methods exact_beam --depths $DEPTHS --puzzles 20 \
      --out runs/post2/puzzles_exact_beam_${DEPTHS//,/}.json ;;
  random)
    python scripts/search/puzzle_search.py --methods random_beam --depths 1,2,3,4,5,6,7,8 --puzzles 20 \
      --out runs/post2/puzzles_random_beam.json ;;
  *)
    python scripts/search/puzzle_search.py "$1" --methods "${2:-beam}" --depths 1,2,3,4,5,6,7,8 --puzzles 20 ;;
esac
