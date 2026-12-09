#!/bin/bash
# The copy-the-input baseline, scored by the same evaluator on each seed's split. No training.
#SBATCH --job-name=dreamer-copy
#SBATCH --partition=short_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export DREAMER_DEVICE=cpu
for seed in 0 1; do
  python scripts/evaluate.py --copy runs/post1/copy_seed${seed} --config runs/post1/chain_seed${seed}/config.yaml
done
