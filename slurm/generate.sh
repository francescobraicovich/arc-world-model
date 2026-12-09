#!/bin/bash
# The 1M-transition buffer, regenerated with arc3 (seed 0) on a CPU node.
#   sbatch slurm/generate.sh
#SBATCH --job-name=dreamer-data
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
cd ../arc3
python buffer/rb_generator_factorized.py --buffer-size 1000000 \
  --out ../I-have-a-dreamer/data/rb_mixed100000010_default.pt
