#!/bin/bash
#SBATCH --job-name=dreamer-irreducible-base
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=6
#SBATCH --exclusive
#SBATCH --mem=16000
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
# One model-free baseline on a view of the irreducible suite, hidden depths in separate processes (one CPU each) on an exclusive node.
#   sbatch slurm/search/puzzle_suite_irreducible_baselines.sh best                 # the 3-pair view, depths 1 to 6, budget 1,000,000 runs
#   sbatch slurm/search/puzzle_suite_irreducible_baselines.sh bfs 3 1,2            # breadth-first only where it can finish
#   sbatch slurm/search/puzzle_suite_irreducible_baselines.sh exact_beam 2         # the 2-pair view
# Arguments: method, number of pairs (default 3), depths (default 1,2,3,4,5,6).
# Writes runs/post2/puzzle_suite_irreducible[_examples<n>]_<method>.json and runs/post2/hardware_puzzle_suite_irreducible[_examples<n>]_<method>.txt
# (node, lscpu and the number of processes sharing it); the 3-pair view has no suffix.

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
METHOD=$1
EXAMPLES=${2:-3}
DEPTHS=${3:-1,2,3,4,5,6}
NAME=puzzle_suite_irreducible
[ "$EXAMPLES" = 3 ] || NAME=${NAME}_examples${EXAMPLES}
(hostname; echo "processes in this job: $(echo $DEPTHS | tr ',' '\n' | wc -l); node allocated exclusively"; lscpu) > runs/post2/hardware_${NAME}_${METHOD}.txt
PIDS=()
for DEPTH in ${DEPTHS//,/ }; do
  python scripts/search/puzzle_search.py --methods $METHOD --depths $DEPTH --puzzles 100 --puzzle-file data/puzzle_suite_irreducible_examples${EXAMPLES}.pt \
    --budget 1000000 --out runs/post2/${NAME}_${METHOD}_depth${DEPTH}.json &
  PIDS+=($!)
done
for PID in "${PIDS[@]}"; do wait $PID; done
python - ${NAME}_${METHOD} "$DEPTHS" <<'PY'
import json
import pathlib
import sys

stem, depths = sys.argv[1], sys.argv[2].split(",")
merged = {}
for depth in depths:
    merged.update(json.loads(pathlib.Path(f"runs/post2/{stem}_depth{depth}.json").read_text()))
pathlib.Path(f"runs/post2/{stem}.json").write_text(json.dumps(merged, indent=1))
PY
