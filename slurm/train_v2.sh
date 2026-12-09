#!/bin/bash
# One cell of the 2 x 2 on data v2 (arc3 docs/project/plan.md, 7.3) and its evaluation, on one GPU.
#   sbatch slurm/train_v2.sh supervised_compositional 0
#   sbatch slurm/train_v2.sh supervised_holistic 0 v2_trial train_rows=1000000 action_table_lr_multiplier=30
# Arguments: the cell (configs/cluster_scale/v2_<cell>.yaml), the seed, the runs/ subfolder (default: v2), then --set
# overrides. The run is runs/<group>/<cell>_seed<seed>, or runs/<group>/<cell>_seed<seed>_<RUN_SUFFIX> when the
# environment variable RUN_SUFFIX is set (sbatch --export=ALL,RUN_SUFFIX=x30), so runs that differ only in an override
# do not share a folder. The best checkpoint is scored on the validation and test sets (eval_v2.json), and every
# rows-seen snapshot on the validation sets (eval_rows<N>.json).
#SBATCH --job-name=dreamer-v2
#SBATCH --partition=gpunew,gpuh200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64000
#SBATCH --time=24:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
CELL=$1
SEED=${2:-0}
GROUP=${3:-v2}
shift $(( $# < 3 ? $# : 3 ))
EXTRA=()
for kv in "$@"; do EXTRA+=(--set "$kv"); done
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer

export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export DREAMER_GIT_SHA=$(cat GIT_SHA 2>/dev/null || echo unknown)

RUN=runs/${GROUP}/${CELL}_seed${SEED}${RUN_SUFFIX:+_$RUN_SUFFIX}
nvidia-smi -L
if [ ! -f "$RUN/metrics.json" ]; then
  python scripts/train.py configs/cluster_scale/v2_$CELL.yaml --set seed=$SEED --set checkpoint_dir=$RUN "${EXTRA[@]}"
fi
if [ ! -f "$RUN/eval_v2.json" ]; then
  python scripts/evaluate_v2.py "$RUN" --splits val test
fi
for snapshot in "$RUN"/snapshot_rows*.pth; do
  [ -f "$snapshot" ] || continue
  rows=$(basename "$snapshot" .pth); rows=${rows#snapshot_rows}
  if [ ! -f "$RUN/eval_rows$rows.json" ]; then
    python scripts/evaluate_v2.py "$RUN" --checkpoint "$(basename "$snapshot")" --resamples 100 --out "eval_rows$rows.json"
  fi
done
