#!/bin/bash
#SBATCH --job-name=dreamer-audit
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32000
#SBATCH --time=04:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
# Which puzzles have a program of one or two actions that solves them (exact, exhaustive).
#   sbatch slurm/puzzles/audit_puzzles.sh        # -> results/search/puzzle_audit.json

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
python scripts/puzzles/audit_puzzles.py --workers 16
