#!/bin/bash
# Step 7's gate and the closed-form control on the calibration suite (arc3 docs/project/plan.md 7.4; decisions.md point 1),
# with the per-node GPU cost of every network arm and setting. One H100, 16 cores.
#   sbatch slurm/search/gate.sh
#SBATCH --job-name=gate
#SBATCH --partition=gpunew
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128000
#SBATCH --time=03:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
set -euo pipefail
RUN=runs/v2/reward_head_supervised_compositional_seed0
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
nvidia-smi -L; lscpu | grep "Model name"
python scripts/search/gate.py data/depth_suite_val.json --run-dir "$RUN" --workers "$SLURM_CPUS_PER_TASK" \
  --out runs/search_v2/gate.json "$@"
