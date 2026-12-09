#!/bin/bash
# Steps 8 and 9: a CPU arm (environment = A, or floor) on a depth suite, all cores of one node, one puzzle at a time.
#   sbatch -p medium_cpu -w cnode05 --cpus-per-task=40 slurm/search/run_cpu_arm.sh val environment 0/4
# Arguments: the suite (val or test), the arm, the shard i/n; extra arguments go to run_tree_search.py.
# Output: runs/search_v2/<suite>/<arm>.<i>of<n>.jsonl (resumable).
#SBATCH --job-name=tree-cpu
#SBATCH --exclusive
#SBATCH --mem=200000
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
set -euo pipefail
SUITE=${1:?val or test}; ARM=${2:?environment or floor}; SHARD=${3:-0/1}; shift $(( $# < 3 ? $# : 3 ))
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
lscpu | grep "Model name"
python scripts/search/run_tree_search.py data/depth_suite_"$SUITE".json --arm "$ARM" --workers "$SLURM_CPUS_PER_TASK" \
  --shard "$SHARD" --out runs/search_v2/"$SUITE"/"$ARM".${SHARD/\//of}.jsonl "$@"
