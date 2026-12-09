#!/bin/bash
# Step 8: arm A's node throughput on one CPU node type, asking for all of its cores, before calibration (arc3 docs/project/decisions.md, "Steps 8 and 9").
#   sbatch -p debug_cpu --qos=debug -w cnode05 --cpus-per-task=40 slurm/search/benchmark_environment.sh 1,8,16,32,40
#   sbatch -p debug_cpu --qos=debug -w cnode01 --cpus-per-task=24 slurm/search/benchmark_environment.sh 1,8,16,24
#   sbatch -p debug_gpunew --qos=debug --cpus-per-task=32 slurm/search/benchmark_environment.sh 1,8,16,32   # all 32 cores, no GPU
#SBATCH --job-name=bench-env
#SBATCH --mem=64000
#SBATCH --time=00:15:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
set -euo pipefail
WORKERS=${1:?a comma list of worker counts}
SUITE=${2:-data/depth_suite_val.json}
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
lscpu | grep "Model name"
python scripts/search/benchmark_environment.py "$SUITE" --workers "$WORKERS" --nodes 600 --puzzles 3 \
  --out runs/search_v2/benchmark/environment_$(hostname -s).json
