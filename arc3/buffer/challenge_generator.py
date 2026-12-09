"""
Challenge Generator for ARC-style Tasks.

Generates synthetic ARC challenges: for each challenge, builds a random
"ideal" action-sequence program, then applies that exact program to several
independently-sampled random grids to produce train pairs (input+output)
and one test pair (input only, output held back as the solution).

Writes two things from the same generation run, so they line up by
construction:
  - ARC-standard JSON (train/test pairs) -- buffer/challenge_generator_config.yaml
  - a flattened, action-conditioned transition table in the replay-buffer
    .pt schema (state/action/colour/mask/next_state/reward/...), one row per
    step of every example's trace, for training a step-level world model on
    task-structured (not purely random) data. See build_traces_pt().

Usage:
    python buffer/challenge_generator.py

Configuration:
    All settings are loaded from buffer/challenge_generator_config.yaml
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from env import ARCEnv
from action_space import ARCActionSpace
from dsl.utils.padding import pad_grid, unpad_grid
from buffer.generation_core import (
    ARC_MAX_COLOR,
    generate_ideal_action_plan,
    load_yaml_config,
    sample_random_grid,
    seed_everything,
    trace_action_sequence,
)
from buffer.rb_generator_factorized import create_transition_dict

POISSON_EXAMPLES_LAMBDA = 3
MIN_EXAMPLES = 2
MAX_EXAMPLES = 6
MAX_PLAN_RETRIES = 100      # resample a whole new plan+grid this many times
MAX_EXAMPLE_RETRIES = 50    # resample one example's input grid this many times


def generate_challenge_key(existing_keys: Set[str]) -> str:
    """Unique random 8-character hex challenge key, e.g. "007bbfb7"."""
    while True:
        key = "".join(random.choices("0123456789abcdef", k=8))
        if key not in existing_keys:
            existing_keys.add(key)
            return key


def _sample_effective_trace(
    env: ARCEnv,
    action_space: ARCActionSpace,
    action_sequence: List[int],
    grid_shape_lambda: Tuple[float, float],
    num_colors: int,
    canvas_size: int,
    rng: np.random.Generator,
    max_attempts: int = MAX_EXAMPLE_RETRIES,
) -> Optional[List[np.ndarray]]:
    """
    A full trace [input, ..., output] for this program on a fresh random
    grid, resampled until every step of the program actually changes the
    grid without collapsing it to one colour.

    A program validated only on the one grid it was built from can easily be
    a no-op elsewhere -- e.g. a `colour_7`-selecting action does nothing to a
    grid that never contains colour 7 -- or can collapse an *intermediate*
    step to a single colour even when the final input/output pair looks
    fine. Checking every step (not just start vs. end) is what catches both.
    Returns None if no valid trace turns up within `max_attempts`.
    """
    row_lambda, col_lambda = grid_shape_lambda
    for _ in range(max_attempts):
        input_grid = sample_random_grid(rng, row_lambda, col_lambda, num_colors, max_size=canvas_size)
        trace = trace_action_sequence(env, action_space, input_grid, action_sequence, use_non_collapsing=True)
        if trace is not None and not np.array_equal(trace[0], trace[-1]):
            return trace
    return None


def generate_challenge(
    env: ARCEnv,
    action_space: ARCActionSpace,
    canvas_size: int,
    grid_shape_lambda: Tuple[float, float],
    num_colors: int,
    lambda_poisson: float,
    rng: np.random.Generator,
    use_non_collapsing: bool = True,
    reject_actions_with_no_change: bool = True,
) -> Dict[str, Any]:
    """
    One challenge: a random action-sequence program, applied to
    Poisson(3)-many (clipped to [2, 6]) train grids plus one test grid, all
    independently sampled and all confirmed to actually be changed -- at
    every step, not just overall -- by the program.
    """
    row_lambda, col_lambda = grid_shape_lambda

    for retry in range(MAX_PLAN_RETRIES):
        plan_grid = sample_random_grid(rng, row_lambda, col_lambda, num_colors, max_size=canvas_size)
        num_plan_steps = max(1, int(rng.poisson(lambda_poisson)))

        try:
            action_sequence, _ = generate_ideal_action_plan(
                env=env,
                action_space=action_space,
                initial_grid=plan_grid,
                num_plan_steps=num_plan_steps,
                use_non_collapsing=use_non_collapsing,
                reject_no_change=reject_actions_with_no_change,
            )
        except RuntimeError:
            continue  # this plan grid couldn't produce a valid program; try another

        num_train_examples = int(np.clip(rng.poisson(POISSON_EXAMPLES_LAMBDA), MIN_EXAMPLES, MAX_EXAMPLES))

        train_traces = []
        ok = True
        for _ in range(num_train_examples):
            trace = _sample_effective_trace(
                env, action_space, action_sequence, grid_shape_lambda, num_colors, canvas_size, rng
            )
            if trace is None:
                ok = False
                break
            train_traces.append(trace)

        if not ok:
            continue  # this program is too fragile (mostly no-ops/collapses elsewhere); try a new one

        test_trace = _sample_effective_trace(
            env, action_space, action_sequence, grid_shape_lambda, num_colors, canvas_size, rng
        )
        if test_trace is None:
            continue

        return {
            "train": [{"input": t[0].tolist(), "output": t[-1].tolist()} for t in train_traces],
            "test": [{"input": test_trace[0].tolist()}],
            "solution": test_trace[-1].tolist(),
            "action_sequence": action_sequence,
            "train_traces": train_traces,
            "test_trace": test_trace,
        }

    raise RuntimeError(
        f"Failed to generate a non-degenerate challenge after {MAX_PLAN_RETRIES} attempts. "
        "Consider relaxing constraints or adjusting generation parameters."
    )


def generate_all_challenges(
    env: ARCEnv,
    action_space: ARCActionSpace,
    num_challenges: int,
    canvas_size: int,
    grid_shape_lambda: Tuple[float, float],
    num_colors: int,
    lambda_poisson: float,
    rng: np.random.Generator,
    train_test_split: float = 0.9,
    use_non_collapsing: bool = True,
    reject_actions_with_no_change: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, List], Dict[str, Any], Dict[str, List], Dict[str, Any], Dict[str, Any]]:
    """Generate `num_challenges` challenges and split them train/test.

    Returns (train_challenges, train_solutions, test_challenges, test_solutions,
    train_traces, test_traces) -- the last two map challenge_key -> {
    "action_sequence", "train_traces", "test_trace" } for build_traces_pt().
    """
    existing_keys: Set[str] = set()
    all_challenges: Dict[str, Any] = {}
    all_solutions: Dict[str, Any] = {}
    all_traces: Dict[str, Any] = {}

    print(f"Generating {num_challenges} challenges...")
    for i in range(num_challenges):
        challenge_key = generate_challenge_key(existing_keys)
        challenge_data = generate_challenge(
            env=env,
            action_space=action_space,
            canvas_size=canvas_size,
            grid_shape_lambda=grid_shape_lambda,
            num_colors=num_colors,
            lambda_poisson=lambda_poisson,
            rng=rng,
            use_non_collapsing=use_non_collapsing,
            reject_actions_with_no_change=reject_actions_with_no_change,
        )
        all_challenges[challenge_key] = {"train": challenge_data["train"], "test": challenge_data["test"]}
        all_solutions[challenge_key] = [challenge_data["solution"]]
        all_traces[challenge_key] = {
            "action_sequence": challenge_data["action_sequence"],
            "train_traces": challenge_data["train_traces"],
            "test_trace": challenge_data["test_trace"],
        }

        if (i + 1) % 10 == 0 or (i + 1) == num_challenges:
            print(f"Generated {i + 1}/{num_challenges} challenges...\r", end="")
    print()

    challenge_keys = list(all_challenges.keys())
    random.shuffle(challenge_keys)
    num_train = int(len(challenge_keys) * train_test_split)
    train_keys, test_keys = challenge_keys[:num_train], challenge_keys[num_train:]

    train_challenges = {k: all_challenges[k] for k in train_keys}
    train_solutions = {k: all_solutions[k] for k in train_keys}
    test_challenges = {k: all_challenges[k] for k in test_keys}
    test_solutions = {k: all_solutions[k] for k in test_keys}
    train_traces = {k: all_traces[k] for k in train_keys}
    test_traces = {k: all_traces[k] for k in test_keys}

    print(f"Split: {len(train_challenges)} training challenges, {len(test_challenges)} test challenges")
    return train_challenges, train_solutions, test_challenges, test_solutions, train_traces, test_traces


def save_challenges_to_json(
    train_challenges: Dict[str, Any],
    train_solutions: Dict[str, List],
    test_challenges: Dict[str, Any],
    test_solutions: Dict[str, List],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    files_to_save = [
        ("training-challenges.json", train_challenges),
        ("training-solutions.json", train_solutions),
        ("test-challenges.json", test_challenges),
        ("test-solutions.json", test_solutions),
    ]
    for filename, data in files_to_save:
        filepath = output_dir / filename
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved {filepath}")


def build_traces_pt(
    challenge_traces: Dict[str, Any],
    env: ARCEnv,
    action_space: ARCActionSpace,
    canvas_size: int,
) -> Dict[str, Any]:
    """
    Flatten every example's trace into one row per step, replaying each
    through env.step() (not just apply_action()) so reward/done come from
    the real env, in the same replay-buffer .pt schema
    rb_generator_factorized.py produces (state, action_colour/selection/
    transform, colour, selection_mask, next_state, reward, done, shape/
    colour-count stats, step_distance_to_target, transition_type) plus four
    grouping columns this dataset alone needs: challenge_key, example_idx
    (0-based among an example's own train siblings; -1 for the test
    example), is_test, step_idx.

    `transition_type` is kept as "random" (the only value the existing
    training pipeline has actually been run with) rather than introducing a
    new one nothing downstream has been checked against; the real
    provenance lives in the new columns instead.
    """
    rows: List[Dict[str, Any]] = []
    challenge_keys: List[str] = []
    example_indices: List[int] = []
    is_test_flags: List[bool] = []
    step_indices: List[int] = []

    total = len(challenge_traces)
    for done_count, (challenge_key, record) in enumerate(challenge_traces.items()):
        action_sequence = record["action_sequence"]
        examples = [(idx, trace, False) for idx, trace in enumerate(record["train_traces"])]
        examples.append((-1, record["test_trace"], True))

        for example_idx, trace, is_test in examples:
            input_grid, output_grid = trace[0], trace[-1]
            plan_length = len(action_sequence)

            padded_start = pad_grid(input_grid, (canvas_size, canvas_size))
            padded_target = pad_grid(output_grid, (canvas_size, canvas_size))
            obs, _ = env.external_reset(np.stack([padded_start, padded_target], axis=-1))
            assert np.array_equal(unpad_grid(obs[..., 0]), input_grid), \
                "external_reset did not set the expected initial grid"

            for step_idx, action in enumerate(action_sequence):
                state_before = unpad_grid(env.state[..., 0])
                assert np.array_equal(state_before, trace[step_idx]), \
                    "env state diverged from the validated trace before step()"

                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                next_state = unpad_grid(next_obs[..., 0])
                assert np.array_equal(next_state, trace[step_idx + 1]), \
                    "env.step() disagrees with apply_action()'s traced grid"

                rows.append(create_transition_dict(
                    state=state_before,
                    target_state=output_grid,
                    color=info["colour"],
                    selection_mask=info["selection_mask"],
                    action=action,
                    reward=reward,
                    next_state=next_state,
                    done=done,
                    info={
                        "step_distance_to_target": plan_length - step_idx,
                        "transition_type": "random",
                    },
                    canvas_size=canvas_size,
                ))
                challenge_keys.append(challenge_key)
                example_indices.append(example_idx)
                is_test_flags.append(is_test)
                step_indices.append(step_idx)

            assert done, "trace finished without env reporting the target reached"

        if (done_count + 1) % 500 == 0 or (done_count + 1) == total:
            print(f"Traced {done_count + 1}/{total} challenges ({len(rows)} rows so far)...\r", end="")
    print()

    tensor_data = _flatten_transitions(rows)
    tensor_data["challenge_key"] = challenge_keys
    tensor_data["example_idx"] = torch.tensor(example_indices, dtype=torch.int64)
    tensor_data["is_test"] = torch.tensor(is_test_flags, dtype=torch.bool)
    tensor_data["step_idx"] = torch.tensor(step_indices, dtype=torch.int64)
    return tensor_data


def _flatten_transitions(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Same column layout as rb_generator_factorized.save_buffer_to_pt, minus
    the file write -- this needs the dict in memory to add grouping columns."""
    replay_data: Dict[str, list] = {
        "state": [], "target_state": [], "next_state": [], "selection_mask": [],
        "action_colour": [], "action_selection": [], "action_transform": [],
        "reward": [], "done": [], "colour": [],
        "shape_h": [], "shape_w": [],
        "num_colors_grid": [], "most_present_color": [], "least_present_color": [],
        "shape_h_target": [], "shape_w_target": [],
        "num_colors_grid_target": [], "most_present_color_target": [], "least_present_color_target": [],
        "shape_h_next": [], "shape_w_next": [],
        "num_colors_grid_next": [], "most_present_color_next": [], "least_present_color_next": [],
        "transition_type": [], "step_distance_to_target": [],
    }
    for transition in rows:
        replay_data["state"].append(transition["state"])
        replay_data["target_state"].append(transition["target_state"])
        replay_data["next_state"].append(transition["next_state"])
        replay_data["selection_mask"].append(transition["selection_mask"])
        replay_data["reward"].append(transition["reward"])
        replay_data["done"].append(transition["done"])
        replay_data["colour"].append(transition["colour"])

        action = transition["action"]
        replay_data["action_colour"].append(action["colour"])
        replay_data["action_selection"].append(action["selection"])
        replay_data["action_transform"].append(action["transform"])

        for prefix, key in [("", "shape"), ("_target", "shape_target"), ("_next", "shape_next")]:
            shape = transition.get(key, (0, 0))
            replay_data[f"shape_h{prefix}"].append(shape[0])
            replay_data[f"shape_w{prefix}"].append(shape[1])

        for suffix in ["", "_target", "_next"]:
            replay_data[f"num_colors_grid{suffix}"].append(transition.get(f"num_colors_grid{suffix}"))
            replay_data[f"most_present_color{suffix}"].append(transition.get(f"most_present_color{suffix}"))
            replay_data[f"least_present_color{suffix}"].append(transition.get(f"least_present_color{suffix}"))

        info = transition.get("info", {})
        replay_data["transition_type"].append(info.get("transition_type", ""))
        replay_data["step_distance_to_target"].append(info.get("step_distance_to_target", -1))

    tensor_data = {}
    for key, data in replay_data.items():
        tensor_data[key] = data if key == "transition_type" else torch.tensor(np.array(data))
    return tensor_data


def save_traces_to_pt(tensor_data: Dict[str, Any], filepath: str) -> None:
    if len(tensor_data["state"]) == 0:
        raise ValueError("Cannot save an empty trace buffer")
    torch.save(tensor_data, filepath)
    print(f"Saved {filepath}  ({len(tensor_data['state'])} rows)")


def load_config(config_path: str = "buffer/challenge_generator_config.yaml") -> Dict[str, Any]:
    return load_yaml_config(config_path)


def main() -> None:
    config = load_yaml_config("buffer/challenge_generator_config.yaml")

    if config.get("random_num_colors", 10) > ARC_MAX_COLOR:
        raise ValueError(
            f"random_num_colors must be <= {ARC_MAX_COLOR} (ARC palette has colours 0-9 plus colour 10), "
            f"got {config['random_num_colors']}"
        )

    action_space = ARCActionSpace(preset=config.get("action_preset", "default"), mode="factorized")
    rng = seed_everything(config.get("seed"), action_space)

    canvas_size = config.get("canvas_size", 10)
    trace_canvas_size = config.get("trace_canvas_size", 10)

    env = ARCEnv(
        challenges_json=config.get("challenges_json_path", "data/challenges.json"),
        solutions_json=config.get("solutions_json_path", "data/solutions.json"),
        action_space=action_space,
        canvas_size=canvas_size,
        seed=config.get("seed"),
    )

    train_challenges, train_solutions, test_challenges, test_solutions, train_traces, test_traces = \
        generate_all_challenges(
            env=env,
            action_space=action_space,
            num_challenges=config.get("buffer_size", 100),
            canvas_size=canvas_size,
            grid_shape_lambda=(config.get("random_grid_h_lambda", 5), config.get("random_grid_w_lambda", 5)),
            num_colors=config.get("random_num_colors", 10),
            lambda_poisson=config.get("random_lambda_poisson", 25.0),
            rng=rng,
            train_test_split=config.get("train_test_split", 0.8),
        )

    output_dir = Path(__file__).resolve().parent / "data"
    save_challenges_to_json(train_challenges, train_solutions, test_challenges, test_solutions, output_dir)

    if config.get("save_traces", True):
        # A separate ARCEnv at the world model's own canvas size (traces are
        # padded to trace_canvas_size regardless of how big the sampled
        # grids themselves are allowed to be).
        trace_env = ARCEnv(
            challenges_json=config.get("challenges_json_path", "data/challenges.json"),
            solutions_json=config.get("solutions_json_path", "data/solutions.json"),
            action_space=action_space,
            canvas_size=trace_canvas_size,
            seed=config.get("seed"),
        )
        print("\nTracing training challenges...")
        train_tensor_data = build_traces_pt(train_traces, trace_env, action_space, trace_canvas_size)
        save_traces_to_pt(train_tensor_data, str(output_dir / "training-traces.pt"))

        print("Tracing test challenges...")
        test_tensor_data = build_traces_pt(test_traces, trace_env, action_space, trace_canvas_size)
        save_traces_to_pt(test_tensor_data, str(output_dir / "test-traces.pt"))

    print("\nChallenge generation complete!")
    print(f"Total challenges: {len(train_challenges) + len(test_challenges)}")
    print(f"Training challenges: {len(train_challenges)}")
    print(f"Test challenges: {len(test_challenges)}")


if __name__ == "__main__":
    main()
