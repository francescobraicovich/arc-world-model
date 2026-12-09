#!/bin/bash
# Step 8: merge the part files of one suite into data/depth_suite_<split>.json, then audit it (independently of the
# generator) into runs/search_v2/audit_<split>.json.
#   sbatch slurm/puzzles/merge_depth_suite.sh val 10
#SBATCH --job-name=depth-suite-merge
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=24
#SBATCH --mem=64000
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
SPLIT=${1:?val or test}
PER_SET=${2:?puzzles per set and stratum}
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
lscpu | grep "Model name"
python scripts/puzzles/make_depth_suite.py --split "$SPLIT" --depths 4,5,6,7,8,9,10,11,12 --per-set "$PER_SET" --merge
python scripts/puzzles/audit_depth_suite.py data/depth_suite_"$SPLIT".json --workers "$SLURM_CPUS_PER_TASK" \
  --certify-fraction 0.25 --training-data data/v2_full.pt --out runs/search_v2/audit_"$SPLIT".json
