"""
Joint (single-Discrete) Replay Buffer Generator for ARC Environment.

Same idea as rb_generator_factorized.py, but actions are encoded as one
flat int (ARCActionSpace(mode="joint")) instead of a {colour, selection,
transform} dict. Two kinds of episode, chosen per-episode by `p_challenge`:

  - "random": a random grid + a self-generated "ideal" action plan (the
    same approach as the factorized generator), optionally deviating from
    the plan partway through so the buffer also contains off-policy states.
  - "challenge": a real ARC train pair (filtered to `max_grid_dim_h/w`) as
    (initial_state, target_state), rolled out for `num_steps_per_grid`
    random actions. There's no known program that solves a real task, so
    every step here is exploration (reward still shapes toward the real
    target via ARCEnv's overlap-based reward).

Usage:
    python buffer/rb_generator_joint.py

Configuration:
    All settings are loaded from buffer/joint_buffer_config.yaml
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from env import ARCEnv
from action_space import ARCActionSpace
from dsl.utils.padding import unpad_grid, pad_grid
from buffer.utils import (
    count_unique_colors_exclude_padding,
    most_present_color_exclude_padding,
    least_present_color_exclude_padding,
    get_grid_shape,
    validate_colors,
    validate_grid_padding,
)
from buffer.generation_core import (
    ARC_MAX_COLOR,
    filter_grids_by_size,
    generate_ideal_action_plan,
    load_yaml_config,
    sample_random_grid,
    seed_everything,
)

# Historical constant from the original "mixed" mode: fraction of episodes
# drawn from real ARC challenges rather than synthetic random grids.
MIXED_CHALLENGE_PROBABILITY = 0.03


def _compute_grid_statistics(grid: np.ndarray, canvas_size: int, grid_type: str = "grid") -> Dict[str, Any]:
    validate_colors(grid, grid_type)
    if grid.shape[0] > canvas_size or grid.shape[1] > canvas_size:
        raise ValueError(f"{grid_type} exceeds canvas size {canvas_size}: shape={grid.shape}")
    padded_grid = pad_grid(grid, (canvas_size, canvas_size))
    validate_grid_padding(padded_grid, grid.shape, canvas_size, grid_type)
    return {
        "padded": padded_grid,
        "shape": get_grid_shape(grid),
        "num_colors": count_unique_colors_exclude_padding(grid),
        "most_present": most_present_color_exclude_padding(grid),
        "least_present": least_present_color_exclude_padding(grid),
    }


def create_transition_dict(
    state: np.ndarray,
    target_state: np.ndarray,
    action: int,
    reward: float,
    next_state: np.ndarray,
    done: bool,
    info: Dict[str, Any],
    canvas_size: int = 10,
) -> Dict[str, Any]:
    state_stats = _compute_grid_statistics(state, canvas_size, "state")
    target_stats = _compute_grid_statistics(target_state, canvas_size, "target_state")
    next_state_stats = _compute_grid_statistics(next_state, canvas_size, "next_state")

    return {
        "state": state_stats["padded"],
        "target_state": target_stats["padded"],
        "next_state": next_state_stats["padded"],
        "action": int(action),
        "reward": float(reward),
        "done": bool(done),

        "shape": state_stats["shape"],
        "num_colors_grid": state_stats["num_colors"],
        "most_present_color": state_stats["most_present"],
        "least_present_color": state_stats["least_present"],

        "shape_target": target_stats["shape"],
        "num_colors_grid_target": target_stats["num_colors"],
        "most_present_color_target": target_stats["most_present"],
        "least_present_color_target": target_stats["least_present"],

        "shape_next": next_state_stats["shape"],
        "num_colors_grid_next": next_state_stats["num_colors"],
        "most_present_color_next": next_state_stats["most_present"],
        "least_present_color_next": next_state_stats["least_present"],

        "info": info.copy() if info is not None else {},
    }


def generate_buffer_mixed(
    env: ARCEnv,
    action_space: ARCActionSpace,
    buffer_size: int,
    canvas_size: int,
    grid_shape_lambda: Tuple[float, float],
    num_colors: int,
    rng: np.random.Generator,
    lambda_poisson: float = 7.0,
    probability_of_solving: float = 1.0,
    num_steps_per_grid: int = 4,
    skip_no_change_steps: bool = True,
    valid_initial_grids: Optional[List[Tuple[str, int]]] = None,
    p_challenge: float = 0.0,
    use_non_collapsing: bool = True,
    reject_actions_with_no_change: bool = True,
) -> List[Dict[str, Any]]:
    """
    Fill a buffer of `buffer_size` transitions. Each episode is a real ARC
    challenge pair with probability `p_challenge` (requires
    `valid_initial_grids`), otherwise a random grid + self-generated plan.
    Every transition goes through `env.step()`, so reward/termination match
    exactly what the RL env would produce.
    """
    if buffer_size <= 0:
        raise ValueError(f"buffer_size must be positive, got {buffer_size}")
    if p_challenge > 0 and not valid_initial_grids:
        raise ValueError("p_challenge > 0 requires a non-empty valid_initial_grids")

    buffer: List[Dict[str, Any]] = []
    row_lambda, col_lambda = grid_shape_lambda

    while len(buffer) < buffer_size:
        use_challenge = bool(valid_initial_grids) and rng.random() < p_challenge

        if use_challenge:
            task_key, example_index = valid_initial_grids[int(rng.integers(len(valid_initial_grids)))]
            example = env._challenges[task_key]["train"][example_index]
            initial_state = np.array(example["input"], dtype=np.int8)
            target_state = np.array(example["output"], dtype=np.int8)
            # No known program solves a real task -- every step is exploration.
            plan_length = num_steps_per_grid
            ideal_action_sequence: List[Optional[int]] = [None] * plan_length
            probability_of_deviation = 1.0
            transition_type = "challenge"
        else:
            initial_state = sample_random_grid(rng, row_lambda, col_lambda, num_colors, max_size=canvas_size)
            num_plan_steps = max(1, int(rng.poisson(lambda_poisson)))
            try:
                ideal_action_sequence, target_state = generate_ideal_action_plan(
                    env=env,
                    action_space=action_space,
                    initial_grid=initial_state,
                    num_plan_steps=num_plan_steps,
                    use_non_collapsing=use_non_collapsing,
                    reject_no_change=reject_actions_with_no_change,
                )
            except RuntimeError:
                continue  # this grid couldn't produce a valid plan; try another
            plan_length = len(ideal_action_sequence)
            probability_of_deviation = 1.0 - probability_of_solving ** (1.0 / plan_length)
            transition_type = "random"

        padded_start = pad_grid(initial_state, (canvas_size, canvas_size))
        padded_target = pad_grid(target_state, (canvas_size, canvas_size))
        env_state = np.stack([padded_start, padded_target], axis=-1)
        obs, _ = env.external_reset(env_state)
        assert np.array_equal(unpad_grid(obs[..., 0]), initial_state), \
            "external_reset did not set the expected initial grid"

        deviated = use_challenge
        plan_cursor = 0
        step_idx = 0
        while step_idx < plan_length:
            if len(buffer) >= buffer_size:
                break

            if deviated or rng.random() < probability_of_deviation:
                action = int(action_space.sample())
                deviated = True
            else:
                action = ideal_action_sequence[plan_cursor]
                plan_cursor += 1

            state_before = unpad_grid(env.state[..., 0])
            next_obs, reward, terminated, truncated, _info = env.step(action)
            done = terminated or truncated
            next_state = unpad_grid(next_obs[..., 0])
            changed = not np.array_equal(state_before, next_state)

            # Challenge episodes have no known program that reaches the
            # target (deviated=True for their entire length), and once a
            # random episode deviates from its plan, "distance to target" is
            # no longer meaningful either -- both match the -1 ("unknown")
            # sentinel save_buffer_to_pt already falls back to.
            transition = create_transition_dict(
                state=state_before,
                target_state=target_state,
                action=action,
                reward=reward,
                next_state=next_state,
                done=done,
                info={
                    "transition_type": transition_type,
                    "step_distance_to_target": -1 if deviated else plan_length - step_idx,
                },
                canvas_size=canvas_size,
            )
            buffer.append(transition)

            if len(buffer) % 500 == 0 or len(buffer) == buffer_size:
                print(f"[Mixed] {len(buffer)}/{buffer_size} transitions.\r", end="")

            if changed or not skip_no_change_steps:
                step_idx += 1

            # Same plan-vs-execution invariant as the factorized generator:
            # for a random episode that never deviated, env.step() must
            # reproduce what generate_ideal_action_plan() computed via
            # apply_action(). Not applicable to challenge episodes -- there's
            # no known program that reaches a real task's target.
            if done and not deviated and transition_type == "random":
                assert np.array_equal(next_state, target_state), (
                    "Un-deviated plan finished without reaching the target: "
                    "env.step() disagrees with apply_action()'s plan simulation."
                )
            if done:
                break

    print()
    return buffer


def save_buffer_to_pt(buffer: List[Dict[str, Any]], filepath: str) -> None:
    if not buffer:
        raise ValueError("Cannot save empty buffer")

    print(f"Preparing to save {len(buffer)} transitions to {filepath}...")

    replay_data: Dict[str, list] = {
        "state": [], "target_state": [], "next_state": [],
        "action": [], "reward": [], "done": [],
        "shape_h": [], "shape_w": [], "num_colors_grid": [], "most_present_color": [], "least_present_color": [],
        "shape_h_target": [], "shape_w_target": [], "shape_h_next": [], "shape_w_next": [],
        "num_colors_grid_target": [], "most_present_color_target": [], "least_present_color_target": [],
        "num_colors_grid_next": [], "most_present_color_next": [], "least_present_color_next": [],
        "transition_type": [], "step_distance_to_target": [],
    }

    for transition in buffer:
        replay_data["state"].append(transition["state"])
        replay_data["target_state"].append(transition["target_state"])
        replay_data["next_state"].append(transition["next_state"])
        replay_data["action"].append(transition["action"])
        replay_data["reward"].append(transition["reward"])
        replay_data["done"].append(transition["done"])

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

    torch.save(tensor_data, filepath)
    print(f"Successfully saved buffer with {len(buffer)} transitions to {filepath}")


def main() -> None:
    config = load_yaml_config("buffer/joint_buffer_config.yaml")

    if config["random_num_colors"] > ARC_MAX_COLOR:
        raise ValueError(f"random_num_colors must be <= {ARC_MAX_COLOR} (ARC palette constraint)")

    mode = config["mode"]
    p_challenge = {"random": 0.0, "challenge": 1.0, "mixed": MIXED_CHALLENGE_PROBABILITY}.get(mode)
    if p_challenge is None:
        raise ValueError(f"Invalid mode: {mode!r} (expected 'random', 'challenge' or 'mixed')")

    action_space = ARCActionSpace(preset=config["action_preset"], mode="joint")
    rng = seed_everything(config.get("seed"), action_space)

    env = ARCEnv(
        challenges_json=config["challenges_json_path"],
        solutions_json=config["solutions_json_path"],
        action_space=action_space,
        canvas_size=config["canvas_size"],
        seed=config.get("seed"),
    )

    valid_initial_grids = None
    if p_challenge > 0:
        with open(config["challenges_json_path"]) as f:
            challenges_data = json.load(f)
        with open(config["solutions_json_path"]) as f:
            solutions_data = json.load(f)
        valid_initial_grids = filter_grids_by_size(
            challenges_data, solutions_data, config["max_grid_dim_h"], config["max_grid_dim_w"]
        )
        if not valid_initial_grids:
            print(
                f"No initial grids found matching criteria "
                f"(max_h={config['max_grid_dim_h']}, max_w={config['max_grid_dim_w']}). Exiting."
            )
            return

    print("Generating replay buffer...")
    buffer = generate_buffer_mixed(
        env=env,
        action_space=action_space,
        buffer_size=config["buffer_size"],
        canvas_size=config["canvas_size"],
        grid_shape_lambda=(config["random_grid_h_lambda"], config["random_grid_w_lambda"]),
        num_colors=config["random_num_colors"],
        rng=rng,
        lambda_poisson=config["random_lambda_poisson"],
        probability_of_solving=config.get("probability_of_solving", 1.0),
        num_steps_per_grid=config["num_steps_per_grid"],
        skip_no_change_steps=config.get("skip_no_change_steps", True),
        valid_initial_grids=valid_initial_grids,
        p_challenge=p_challenge,
    )

    output_dir = Path(__file__).resolve().parent / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"rb_{mode}_joint_{config['buffer_size']}{config['canvas_size']}_{config['action_preset']}.pt"
    filepath = output_dir / filename

    save_buffer_to_pt(buffer, str(filepath))
    print(f"\nSample transition: shape={buffer[0]['shape']}, "
          f"num_colors={buffer[0]['num_colors_grid']}, "
          f"most_present={buffer[0]['most_present_color']}")


if __name__ == "__main__":
    main()
