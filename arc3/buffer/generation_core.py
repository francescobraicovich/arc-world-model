"""
Shared building blocks for ARC dataset / replay-buffer generation.

`rb_generator_factorized.py`, `rb_generator_joint.py` and
`challenge_generator.py` all need the same three things: a random grid to
start from, a random "ideal" action plan that actually does something to
that grid, and a place to load their YAML config from. This module is the
single place that logic lives, instead of three near-identical copies.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml

from env import ARCEnv
from action_space import ARCActionSpace
from dsl.utils.random_grid import generate_random_grid
from buffer.utils import count_unique_colors

MIN_GRID_SIZE = 2
MAX_GRID_SIZE = 10          # hard ceiling: ARCEnv/ARC palette constraint
ARC_MAX_COLOR = 10          # 0-9 standard palette + colour 10 (see dsl/colour.py)

# How hard to try before giving up. These are safety valves, not tuning
# knobs: hitting either one means the (preset, grid, plan-length) combination
# essentially can't produce a valid plan, and the caller should resample
# rather than hang.
MAX_ATTEMPTS_PER_STEP = 1000
MAX_GRID_RESAMPLES = 100


def sample_grid_shape(
    rng: np.random.Generator,
    row_lambda: float,
    col_lambda: float,
    max_size: int = MAX_GRID_SIZE,
) -> Tuple[int, int]:
    """Poisson-sampled (rows, cols), clipped to [MIN_GRID_SIZE, max_size]."""
    num_rows = int(np.clip(rng.poisson(row_lambda) + 2, MIN_GRID_SIZE, max_size))
    num_cols = int(np.clip(rng.poisson(col_lambda) + 2, MIN_GRID_SIZE, max_size))
    return num_rows, num_cols


def sample_num_colors(rng: np.random.Generator, max_colors: int, lam: float = 3) -> int:
    """Poisson-sampled colour count, clipped to [2, max_colors]."""
    return int(np.clip(rng.poisson(lam) + 2, 2, max_colors))


def sample_random_grid(
    rng: np.random.Generator,
    row_lambda: float,
    col_lambda: float,
    max_colors: int,
    max_size: int = MAX_GRID_SIZE,
) -> np.ndarray:
    """A fresh random grid, honouring both the requested max size and the
    requested max colour count (both are real, config-driven bounds)."""
    shape = sample_grid_shape(rng, row_lambda, col_lambda, max_size)
    n_colors = sample_num_colors(rng, max_colors)
    return generate_random_grid(shape, n_colors, rng=rng)


def generate_ideal_action_plan(
    env: ARCEnv,
    action_space: ARCActionSpace,
    initial_grid: np.ndarray,
    num_plan_steps: int,
    *,
    use_non_collapsing: bool = True,
    reject_no_change: bool = True,
    max_attempts_per_step: int = MAX_ATTEMPTS_PER_STEP,
) -> Tuple[List[int], np.ndarray]:
    """
    Sample `num_plan_steps` actions that each change the grid (and, unless
    disabled, don't collapse it to a single colour). This is the "program"
    a challenge/episode is built around.

    Raises RuntimeError if a step can't find a qualifying action within
    `max_attempts_per_step` tries, instead of hanging forever — some
    (preset, grid) combinations genuinely have no valid next action (e.g. a
    single-colour grid with `reject_no_change=True`).
    """
    action_sequence: List[int] = []
    current_grid = initial_grid.copy()

    for step_idx in range(num_plan_steps):
        for _ in range(max_attempts_per_step):
            action = action_space.sample()
            colour_fn, selection_fn, transform_fn = action_space.decode(action)
            _, _, new_grid = env.apply_action(colour_fn, selection_fn, transform_fn, current_grid)

            if reject_no_change and np.array_equal(new_grid, current_grid):
                continue
            if use_non_collapsing and count_unique_colors(new_grid) <= 1:
                continue

            current_grid = new_grid
            action_sequence.append(action)
            break
        else:
            raise RuntimeError(
                f"No valid action found after {max_attempts_per_step} attempts "
                f"(plan step {step_idx + 1}/{num_plan_steps})."
            )

    return action_sequence, current_grid


def apply_action_sequence(
    env: ARCEnv,
    action_space: ARCActionSpace,
    initial_grid: np.ndarray,
    action_sequence: List[int],
) -> np.ndarray:
    """Apply a fixed action sequence to a grid, no rejection/resampling."""
    current_grid = initial_grid.copy()
    for action in action_sequence:
        colour_fn, selection_fn, transform_fn = action_space.decode(action)
        _, _, current_grid = env.apply_action(colour_fn, selection_fn, transform_fn, current_grid)
    return current_grid


def trace_action_sequence(
    env: ARCEnv,
    action_space: ARCActionSpace,
    initial_grid: np.ndarray,
    action_sequence: List[int],
    use_non_collapsing: bool = True,
) -> List[np.ndarray] | None:
    """
    Like apply_action_sequence, but returns every intermediate grid
    [g0=initial, g1, ..., gL=final] instead of just the final one.

    Returns None if any intermediate grid collapses to a single colour.
    generate_ideal_action_plan() only guarantees non-collapse along the ONE
    grid a program was built from; replaying that same program on a
    different, independently-sampled grid can still collapse it at some
    step even though the final result looks fine. Checking every step here
    (not just start vs. end) is what catches that.
    """
    grids = [initial_grid.copy()]
    current_grid = initial_grid.copy()
    for action in action_sequence:
        colour_fn, selection_fn, transform_fn = action_space.decode(action)
        _, _, current_grid = env.apply_action(colour_fn, selection_fn, transform_fn, current_grid)
        if use_non_collapsing and count_unique_colors(current_grid) <= 1:
            return None
        grids.append(current_grid.copy())
    return grids


def filter_grids_by_size(
    challenges_data: Dict[str, Any],
    solutions_data: Dict[str, Any],
    max_h: int,
    max_w: int,
) -> List[Tuple[str, int]]:
    """(task_key, train_example_index) pairs whose input AND output both fit
    within max_h x max_w. Unlike the sample's own test solution, each train
    example's target is `example['output']` — `solutions_data[task_key]` is
    the held-out *test* solution and has nothing to do with a train pair."""
    valid: List[Tuple[str, int]] = []
    for task_key, challenge in challenges_data.items():
        for i, example in enumerate(challenge.get("train", [])):
            input_grid = np.array(example["input"])
            output_grid = np.array(example["output"])
            if (
                input_grid.shape[0] <= max_h and input_grid.shape[1] <= max_w
                and output_grid.shape[0] <= max_h and output_grid.shape[1] <= max_w
            ):
                valid.append((task_key, i))
    return valid


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """Load+validate a YAML config file, with clear error messages."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        try:
            config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise RuntimeError(f"Failed to parse YAML config {config_path}: {e}")
    if not isinstance(config, dict):
        raise ValueError(f"Config file {config_path} is not a valid YAML mapping.")
    return config


def seed_everything(seed: int | None, action_space: ARCActionSpace) -> np.random.Generator:
    """
    Seed every RNG this pipeline touches and return a Generator to thread
    through grid sampling.

    Three independent RNGs are in play, and missing any one of them makes
    `seed` a no-op for part of the output:
      - Python's `random` module (key generation, train/test shuffling)
      - a numpy Generator for grid sampling (`generate_random_grid` builds
        its own unseeded `default_rng()` if none is passed in)
      - `action_space`'s own gym-space RNG, which `.sample()` draws from
        and which the global `np.random.seed()` does not touch at all.
    """
    import random

    random.seed(seed)
    np.random.seed(seed)       # legacy global API, kept for anything else that uses it
    action_space.seed(seed)
    return np.random.default_rng(seed)
