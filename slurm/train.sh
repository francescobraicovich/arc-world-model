#!/bin/bash
# One training run plus its evaluation, on one GPU.
#   sbatch slurm/train.sh configs/cluster_scale/chain.yaml 0
#   sbatch slurm/train.sh configs/cluster_scale/chain.yaml 0 pilot num_epochs=10 buffer_path=data/x.pt
# The third argument names the runs/ subfolder (default: post1); any further
# arguments are --set overrides.
# Job settings follow the user's other projects on this cluster (H200 partition,
# out/ and err/ logs, mail on end). Logs land in out/<job>_<id>.out.
#SBATCH --job-name=dreamer
#SBATCH --partition=long_gpuh200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=50000
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
#SBATCH --mail-type=END
#SBATCH --mail-user=francesco.braicovich@studbocconi.it

set -euo pipefail
CONFIG=$1
SEED=${2:-0}
GROUP=${3:-post1}
shift $(( $# < 3 ? $# : 3 ))
EXTRA=()
for kv in "$@"; do EXTRA+=(--set "$kv"); done
module load miniconda3 2>/dev/null || true
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer

export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export DREAMER_GIT_SHA=$(cat GIT_SHA 2>/dev/null || echo unknown)

NAME=$(basename "$CONFIG" .yaml)
RUN=runs/${GROUP}/${NAME}_seed${SEED}
nvidia-smi -L
if [ ! -f "$RUN/metrics.json" ]; then
  python scripts/train.py "$CONFIG" --set seed=$SEED --set checkpoint_dir=$RUN "${EXTRA[@]}"
fi
if [ ! -f "$RUN/eval.json" ]; then
  python scripts/evaluate.py "$RUN"
fi
