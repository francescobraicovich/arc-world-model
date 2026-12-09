#!/bin/bash
# Step 9: a network arm (gradient = B, scored = C, control) on a depth suite: one H100, 16 cores for the interpreter.
#   sbatch slurm/search/run_gpu_arm.sh test gradient 0/1   (B and control default to the registered R = 16, S = 5)
# Output: runs/search_v2/<suite>/<arm>.<i>of<n>.jsonl (resumable).
#SBATCH --job-name=tree-gpu
#SBATCH --partition=gpunew
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128000
#SBATCH --time=12:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
set -euo pipefail
SUITE=${1:?val or test}; ARM=${2:?gradient, scored or control}; SHARD=${3:-0/1}; shift $(( $# < 3 ? $# : 3 ))
RUN=runs/v2/reward_head_supervised_compositional_seed0
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
nvidia-smi -L; lscpu | grep "Model name"
python scripts/search/run_tree_search.py data/depth_suite_"$SUITE".json --arm "$ARM" --run-dir "$RUN" \
  --workers "$SLURM_CPUS_PER_TASK" --shard "$SHARD" --out runs/search_v2/"$SUITE"/"$ARM".${SHARD/\//of}.jsonl "$@"
