#!/bin/bash
# Frequency-prior and random orders for the search experiment (no model).
#SBATCH --job-name=dreamer-search-ref
#SBATCH --partition=short_cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16000
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
python scripts/search/one_step_search.py --prior-only --tasks 300
