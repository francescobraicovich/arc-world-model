#!/bin/bash
# The 50-step programs every run is scored on (src/dreamer/deep_rollout.py): start grids from the validation split,
# true grids from arc3's DSL. Needs ../arc3 and data/v2_full.pt, data/v2_eval.pt. Writes data/v2_rollout50.pt (+ .json).
#   jid=$(sbatch --parsable slurm/build_deep_rollouts.sh)
#   sbatch --dependency=afterok:$jid slurm/evaluate_deep_rollouts.sh runs/v2/supervised_compositional_seed0 ...
#SBATCH --job-name=dreamer-v2-rollout50-build
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=48000
#SBATCH --time=02:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
python scripts/build_deep_rollouts.py --programs 4000 --out data/v2_rollout50.pt
