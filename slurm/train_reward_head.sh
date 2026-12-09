#!/bin/bash
# Step 7 (arc3 docs/project/plan.md, 7.4): the variational network with the reward head, one seed, at the real size, then
# its scoring: the world model on every set (eval_v2.json) and the reward head by outcome (eval_reward.json).
#   sbatch slurm/train_reward_head.sh supervised_compositional      # the winning cell of the 2 x 2 (its name)
#   sbatch slurm/train_reward_head.sh unsupervised_compositional    # colour and mask losses off
# A holistic cell has no variational form, so only the two compositional cells are accepted. The run is
# runs/v2/reward_head_<cell>_seed0.
#SBATCH --job-name=dreamer-v2-reward
#SBATCH --partition=gpunew
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96000
#SBATCH --time=24:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
CELL=${1:?the winning cell: supervised_compositional or unsupervised_compositional}
case "$CELL" in
  supervised_compositional) EXTRA=() ;;
  unsupervised_compositional) EXTRA=(--set loss_weights.color=0.0 --set loss_weights.mask=0.0) ;;
  *) echo "the reward head is built on a compositional cell, not $CELL" >&2; exit 2 ;;
esac
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export WANDB_MODE=disabled PYTHONUNBUFFERED=1
export DREAMER_GIT_SHA=$(cat GIT_SHA 2>/dev/null || echo unknown)

RUN=runs/v2/reward_head_${CELL}_seed0
nvidia-smi -L
if [ ! -f "$RUN/metrics.json" ]; then
  python scripts/train.py configs/cluster_scale/v2_reward_head.yaml --set seed=0 --set checkpoint_dir=$RUN "${EXTRA[@]}"
fi
[ -f "$RUN/eval_v2.json" ] || python scripts/evaluate_v2.py "$RUN" --splits val test
[ -f "$RUN/eval_reward.json" ] || python scripts/evaluate_reward.py "$RUN" --splits val test
