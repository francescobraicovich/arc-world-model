#!/bin/bash
# Score runs on the 50-step programs (data/v2_rollout50.pt, from slurm/build_deep_rollouts.sh): loss, exact match and
# cell accuracy at every step, open loop and teacher forced. Writes <run>/eval_deep.json; an existing file is kept.
#   sbatch slurm/evaluate_deep_rollouts.sh runs/v2/supervised_compositional_seed0 runs/v2/supervised_holistic_seed0 ...
# A snapshot: scripts/evaluate_deep_rollouts.py <run> --checkpoint snapshot_rows5000000.pth --out eval_deep_rows5000000.json
#SBATCH --job-name=dreamer-v2-rollout50
#SBATCH --partition=gpunew
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48000
#SBATCH --time=04:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
[ $# -ge 1 ] || { echo "give the run directories" >&2; exit 2; }
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export WANDB_MODE=disabled PYTHONUNBUFFERED=1
nvidia-smi -L
for RUN in "$@"; do
  [ -f "$RUN/eval_deep.json" ] || python scripts/evaluate_deep_rollouts.py "$RUN"
done
