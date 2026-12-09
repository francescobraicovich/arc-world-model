#!/bin/bash
# Step 8 (arc3 docs/project/plan.md 7.1): the depth-stratified puzzle suite, one array task per depth.
#   jid=$(sbatch --parsable --array=0-8 slurm/puzzles/make_depth_suite.sh val 10)     # calibration suite, 10 per set
#   jid=$(sbatch --parsable --array=0-8 slurm/puzzles/make_depth_suite.sh test 20)    # reported suite, 20 per set
#   sbatch --dependency=afterok:$jid slurm/puzzles/merge_depth_suite.sh val 10
# Each task writes data/parts/depth_suite_<split>_<source>_depth<d>.json and skips a part that is already complete.
#SBATCH --job-name=depth-suite
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=24
#SBATCH --mem=64000
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%A_%a.out
#SBATCH --error=err/%x_%A_%a.err

set -euo pipefail
SPLIT=${1:?val or test}
PER_SET=${2:?puzzles per set and stratum}
DEPTHS=(4 5 6 7 8 9 10 11 12)
DEPTH=${DEPTHS[$SLURM_ARRAY_TASK_ID]}
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
lscpu | grep "Model name"
python scripts/puzzles/make_depth_suite.py --split "$SPLIT" --depths "$DEPTH" --per-set "$PER_SET" \
  --workers "$SLURM_CPUS_PER_TASK" --arc-dir data/arc1
