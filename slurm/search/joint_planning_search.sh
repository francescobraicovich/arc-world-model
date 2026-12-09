#!/bin/bash
#SBATCH --job-name=dreamer-joint-planning
#SBATCH --partition=short_gpunew
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --time=01:05:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
# Joint multi-step planning by gradient descent through a differentiable rollout (depths 2 and 3).
#   sbatch slurm/search/joint_planning_search.sh runs/post1/chain_seed0 [extra arguments of joint_planning_search.py]
# For runs longer than an hour submit with --partition=medium_gpunew --time=06:00:00.
# Results: <run>/joint_planning.json, or the file named by --out.

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
RUN=$1
shift
python scripts/search/joint_planning_search.py "$RUN" --depths 2,3 --puzzles 20 "$@"
