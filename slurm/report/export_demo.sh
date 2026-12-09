#!/bin/bash
# Real model outputs for the writeup's interactive figures.
#SBATCH --job-name=dreamer-demo
#SBATCH --partition=short_gpuh200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
python scripts/report/export_demo.py runs/post1/chain_seed0 runs/post1/flat_seed0 runs/post1/cnn_seed0 --out runs/post1/demo.json
