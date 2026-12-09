#!/bin/bash
# Recall@K of gradient-search action proposals on one-step tasks (depth 1), one network per job.
#   sbatch slurm/search/proposal_recall.sh runs/post1/chain_seed0 OUTPUT_NAME TASK_START TASK_STOP "settings one" "settings two" ...
# Each settings string is like "start=diverse,objective=cross_entropy,snapping=euclidean,steps=30,restarts=8,rescore=0".
# Tuning set: tasks 100 to 300. Reported set: tasks 0 to 100. Output: <run>/<OUTPUT_NAME>.json
# The partition can be changed on the command line, for example: sbatch --partition=short_gpunew ...
#SBATCH --job-name=dreamer-proposal-recall
#SBATCH --partition=medium_gpunew
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
RUN=$1
NAME=$2
START=$3
STOP=$4
shift 4
python scripts/search/proposal_recall.py "$RUN" --task-start "$START" --task-stop "$STOP" --out "$RUN/$NAME.json" --settings "$@"
