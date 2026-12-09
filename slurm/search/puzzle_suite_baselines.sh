#!/bin/bash
#SBATCH --job-name=dreamer-suitebase
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=6
#SBATCH --mem=16000
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
# One model-free baseline on the puzzle suite, hidden depths 1 to 6 in six processes at once (one CPU each), 50 puzzles per depth.
#   sbatch slurm/search/puzzle_suite_baselines.sh bfs            # breadth-first, budget 1,000,000 interpreter runs
#   sbatch slurm/search/puzzle_suite_baselines.sh best           # best-first, the same budget
#   sbatch slurm/search/puzzle_suite_baselines.sh random_beam    # beam of width 8 over 64 random actions per entry
#   sbatch slurm/search/puzzle_suite_baselines.sh exact_beam     # beam of width 8 over all 2,484 actions, exact children
# Writes runs/post2/puzzle_suite_<method>.json (interpreter runs and seconds per puzzle) and
# runs/post2/hardware_puzzle_suite_<method>.txt (node and lscpu).

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
METHOD=$1
(hostname; lscpu) > runs/post2/hardware_puzzle_suite_${METHOD}.txt
PIDS=()
for DEPTH in 1 2 3 4 5 6; do
  python scripts/search/puzzle_search.py --methods $METHOD --depths $DEPTH --puzzles 50 --puzzle-file data/puzzle_suite.pt \
    --budget 1000000 --out runs/post2/puzzle_suite_${METHOD}_depth${DEPTH}.json &
  PIDS+=($!)
done
for PID in "${PIDS[@]}"; do wait $PID; done
python - $METHOD <<'PY'
import json
import pathlib
import sys

method = sys.argv[1]
merged = {}
for depth in range(1, 7):
    merged.update(json.loads(pathlib.Path(f"runs/post2/puzzle_suite_{method}_depth{depth}.json").read_text()))
pathlib.Path(f"runs/post2/puzzle_suite_{method}.json").write_text(json.dumps(merged, indent=1))
PY
