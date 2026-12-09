#!/bin/bash
# Merge the shards of data v2 into ../arc3/buffer/data/v2/full.pt (+ manifest), then validate the result: rows replayed in
# the DSL and in the environment, trajectories and splits (arc3 buffer/validate_data_v2.py). See generate_v2_shard.sh.
# The evaluation sets (buffer/data/v2/eval) are small and were made once, locally; copy eval.pt and eval.manifest.json
# next to full.pt.
#SBATCH --job-name=dreamer-data-v2-merge
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=48000
#SBATCH --time=04:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
cd ../arc3
test "$(ls buffer/data/v2/full.part*.pt | wc -l)" -eq 200
python -m buffer.data_v2 merge --out buffer/data/v2/full
python -m buffer.validate_data_v2 buffer/data/v2/full --rows 20000 --groups 10000
# Hand the data to the world model: links in I-have-a-dreamer/data, and the file of held-out action triples, written
# once here so that training jobs that start together only read it.
cd ../I-have-a-dreamer
ln -sf ../../arc3/buffer/data/v2/full.pt data/v2_full.pt
ln -sf ../../arc3/buffer/data/v2/full.manifest.json data/v2_full.manifest.json
python - <<'PYTHON'
from src.dreamer.config import load_config, rename_legacy_keys
from src.dreamer.data import ReplayBufferDataset
from src.dreamer.data.holdout import apply_holdout
from src.dreamer.data.splits import split_dataset
config = rename_legacy_keys(load_config("configs/cluster_scale/v2_base.yaml"))
dataset = ReplayBufferDataset(config["buffer_path"])
train, val, info = split_dataset(dataset, config["buffer_path"], config["seed"], config["val_fraction"], config["split_dir"])
train, val, _ = apply_holdout(train, val, config, info)
print(f"{len(train):,} training rows, {len(val):,} validation rows after the hold-out")
PYTHON
