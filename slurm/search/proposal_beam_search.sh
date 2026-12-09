#!/bin/bash
#SBATCH --job-name=dreamer-proposal-beam
#SBATCH --partition=short_gpunew
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --time=01:10:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
# Beam search over gradient proposals (src/dreamer/search/proposal_beam.py) on the puzzle suite, one network per job.
#   sbatch slurm/search/proposal_beam_search.sh runs/post2/chain_vae_seed0 [extra arguments of proposal_beam_search.py]
# Examples of extra arguments: --methods proposal_beam --depths 3,4 --puzzles 50 --count 64 --suffix _depth34
#   --puzzle-file data/puzzle_suite_irreducible_examples3.pt
# Longer than an hour: sbatch --partition=medium_gpunew --time=06:00:00 ...
# Results: <run>/<method><suffix>.json for each method; the hardware is in the JSON.

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
RUN=$1
shift
python scripts/search/proposal_beam_search.py "$RUN" "$@"
