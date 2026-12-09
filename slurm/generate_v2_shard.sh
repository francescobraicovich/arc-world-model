#!/bin/bash
# Data v2 (arc3 docs/project/plan.md, step 5): about 5M transitions in 200 shards of 25,000 rows. The account may queue
# 30 jobs, so the shards go in 10 array tasks of 20 shards each, 10 at a time on 10 cores.
#   jid=$(sbatch --parsable --array=0-9 slurm/generate_v2_shard.sh)
#   sbatch --dependency=afterok:$jid slurm/generate_v2_merge.sh
# A shard writes ../arc3/buffer/data/v2/full.part<index>.pt (and .json) and is skipped if they exist, so a failed
# array task is rerun by itself: sbatch --array=<failed tasks> slurm/generate_v2_shard.sh. Most of a shard's time is
# the exact "within two actions" check on its validation and test groups (about 15 s a pair), not the rows.
#SBATCH --job-name=dreamer-data-v2
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=64000
#SBATCH --time=04:00:00
#SBATCH --output=out/%x_%A_%a.out
#SBATCH --error=err/%x_%A_%a.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
cd ../arc3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=buffer/data/v2/full
first=$(( SLURM_ARRAY_TASK_ID * 20 ))
seq $first $(( first + 19 )) | xargs -P "$SLURM_CPUS_PER_TASK" -I{} bash -c '
  if [ ! -f '"$OUT"'.part$(printf "%03d" {}).json ]; then
    python -m buffer.data_v2 generate --out '"$OUT"' --shard-index {} --num-shards 200 --rows 5000000 --workers 1
  fi'
for index in $(seq $first $(( first + 19 ))); do test -f $OUT.part$(printf "%03d" $index).json; done
