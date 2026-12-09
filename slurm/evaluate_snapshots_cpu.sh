#!/bin/bash
# Score the rows-seen snapshots of a run on a CPU node while its training still occupies the GPUs (the account may
# use 6 GPUs at a time). Writes eval_rows<N>.json beside each snapshot (validation sets only; an existing file is kept),
# the files slurm/train_v2.sh would write at the end of the run.
#   sbatch slurm/evaluate_snapshots_cpu.sh runs/v2/supervised_compositional_seed0
#SBATCH --job-name=dreamer-v2-snapshots
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48000
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
RUN=${1:?run directory}
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 DREAMER_DEVICE=cpu OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
for snapshot in "$RUN"/snapshot_rows*.pth; do
  rows=$(basename "$snapshot" .pth); rows=${rows#snapshot_rows}
  if [ ! -f "$RUN/eval_rows$rows.json" ]; then
    python scripts/evaluate_v2.py "$RUN" --checkpoint "$(basename "$snapshot")" --resamples 100 --out "eval_rows$rows.json"
  fi
done
