# arc-world-model

Chapter 02 of [**Solving ARC with Deep Reinforcement Learning**](https://francescobraicovich.github.io/arc-agi-with-rl/): a deterministic 2,070-action grid DSL (`arc3/`) and a 41M-parameter transformer world model studying compositional vs holistic action embeddings, intermediate supervision, 50-step autoregressive rollouts, and gradient-based search in variational action space.

**Authors:** Andrea Bonarrigo, Francesco Braicovich, Vittorio Garavelli, Lorenzo Giambra, Filippo Gombac · Hephaestus Applied AI  
*(Authors in alphabetical order.)*

## Series repositories

| Chapter | Repository | Description |
|---|---|---|
| Essay & interactive demos | [`arc-agi-with-rl`](https://github.com/francescobraicovich/arc-agi-with-rl) | Four-page interactive writeup ([live site](https://francescobraicovich.github.io/arc-agi-with-rl/)) |
| 01 / The Environment | [`arc-environment`](https://github.com/francescobraicovich/arc-environment) | Symbolic DSL, grid RL environment, Wolpertinger agent, original report |
| **02 / The World Model** | **`arc-world-model`** (this repo) | Deterministic DSL (`arc3/`), compositional world model, reward head & gradient search |
| 03 / The Dreamer | [`arc-dreamer`](https://github.com/francescobraicovich/arc-dreamer) | Dreamer-style actor-critic trained inside the frozen world model |

## Setup & verification

Python 3.12+ (uses `torch==2.4.1` for exact reproducibility with reported runs):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q tests/
.venv/bin/python -m pytest -q arc3/tests/
```

## Layout

- `src/dreamer/` — world model transformer, compositional/holistic action encoders, variational reward head, evaluation, 50-step rollouts, and gradient search (`search/`)
- `arc3/` — self-contained deterministic 2,070-action DSL (`dsl/`), fast interpreter (`buffer/interpreter.py`), reward (`reward.py`), and re-ARC generators (`rearc/`, MIT Licence)
- `configs/` — YAML experiment configurations (supervised/unsupervised × compositional/holistic + reward head)
- `scripts/` — training, evaluation, deep rollout, reward-head, and search entry points
- `slurm/` — cluster job scripts
- `splits/` — task and holdout split manifests
- `tests/` — unit and integration tests for the world model, search pipeline, and embedded `arc3/` interpreter

## Quickstart

```bash
# Train a world model
python scripts/train.py --config configs/cluster_scale/v2_base.yaml

# Evaluate a trained checkpoint
python scripts/evaluate_v2.py --run runs/<run-id>

# Run single-step gradient-search candidate evaluation
python scripts/search/one_step_search.py runs/<run-id>
```

## Licence

MIT License. The bundled `arc3/rearc/` generators are adapted from Michael Hodel's [re-ARC](https://github.com/michaelhodel/re-arc) (MIT License; see `arc3/rearc/LICENSE` and `arc3/rearc/NOTICE`).
