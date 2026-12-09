"""
Factorized Replay Buffer Generator for ARC Environment.

Generates a replay buffer for training RL agents on ARC: for each episode,
samples a random starting grid, builds an "ideal" random action plan that
reaches some target grid, then executes that plan (optionally deviating
from it partway through, so the buffer also contains off-policy states)
recording one transition per step.

Usage:
    python buffer/rb_generator_factorized.py [--config PATH] [--buffer-size N] [--out PATH]

Configuration:
    All settings are loaded from buffer/factorized_buffer_config.yaml unless
    --config names another file. --buffer-size and --out override the config,
    which is how a small buffer is regenerated to check it against a large one.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    MIN_GRID_SIZE,
    MAX_GRID_SIZE,
    generate_ideal_action_plan,
    load_yaml_config,
    seed_everything,
    sample_random_grid,
)


def _compute_grid_statistics(grid: np.ndarray, canvas_size: int, grid_type: str = "grid") -> Dict[str, Any]:
    """Shape/colour stats for an unpadded grid, plus its padded form."""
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
    color: int,
    selection_mask: np.ndarray,
    action: Dict[str, int],
    reward: float,
    next_state: np.ndarray,
    done: bool,
    info: Dict[str, Any],
    canvas_size: int = 10,
) -> Dict[str, Any]:
    """One padded, stats-annotated transition, ready to append to the buffer."""
    state_stats = _compute_grid_statistics(state, canvas_size, "state")
    target_stats = _compute_grid_statistics(target_state, canvas_size, "target_state")
    next_state_stats = _compute_grid_statistics(next_state, canvas_size, "next_state")

    return {
        "state": state_stats["padded"],
        "target_state": target_stats["padded"],
        "next_state": next_state_stats["padded"],
        "selection_mask": pad_grid(selection_mask.astype(np.int8), (canvas_size, canvas_size)),

        "action": {
            "colour": action["colour"],
            "selection": action["selection"],
            "transform": action["transform"],
        },

        "colour": int(color),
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
    lambda_poisson: float = 25.0,
    probability_of_solving: float = 1.0,
    use_non_collapsing: bool = True,
    reject_actions_with_no_change: bool = True,
) -> List[Dict[str, Any]]:
    """
    Fill a buffer of `buffer_size` transitions from random grids + random
    action plans, executed through `env.step()` so every transition's
    reward/termination bookkeeping is exactly what the RL env would produce.

    `probability_of_solving` is the probability that, for a given episode,
    the plan is executed to the letter. Below 1.0, execution deviates onto
    random actions from some point on (still evaluated against the same
    fixed target), giving the buffer off-policy / "wrong path" transitions
    too — not just examples of the ideal trajectory.
    """
    if buffer_size <= 0:
        raise ValueError(f"buffer_size must be positive, got {buffer_size}")
    if not (MIN_GRID_SIZE <= canvas_size <= MAX_GRID_SIZE):
        raise ValueError(f"canvas_size must be in [{MIN_GRID_SIZE}, {MAX_GRID_SIZE}], got {canvas_size}")
    if not (0.0 <= probability_of_solving <= 1.0):
        raise ValueError(f"probability_of_solving must be in [0, 1], got {probability_of_solving}")

    buffer: List[Dict[str, Any]] = []
    row_lambda, col_lambda = grid_shape_lambda

    while len(buffer) < buffer_size:
        initial_state = sample_random_grid(rng, row_lambda, col_lambda, num_colors, max_size=canvas_size)
        num_plan_steps = max(1, int(rng.poisson(lambda_poisson)))
        probability_of_deviation = 1.0 - probability_of_solving ** (1.0 / num_plan_steps)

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

        padded_start = pad_grid(initial_state, (canvas_size, canvas_size))
        padded_target = pad_grid(target_state, (canvas_size, canvas_size))
        env_state = np.stack([padded_start, padded_target], axis=-1)
        obs, _ = env.external_reset(env_state)
        assert np.array_equal(unpad_grid(obs[..., 0]), initial_state), \
            "external_reset did not set the expected initial grid"

        deviated = False
        for step_idx, ideal_action in enumerate(ideal_action_sequence):
            if len(buffer) >= buffer_size:
                break

            if deviated or rng.random() < probability_of_deviation:
                action = action_space.sample()
                deviated = True
            else:
                action = ideal_action

            # Read state straight from env rather than tracking it ourselves
            # in a parallel variable, so it can never drift out of sync.
            state_before = unpad_grid(env.state[..., 0])
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            next_state = unpad_grid(next_obs[..., 0])

            # Once deviated, "distance to target" is no longer meaningful --
            # we're off the only path known to reach it -- so it matches the
            # -1 ("unknown") sentinel save_buffer_to_pt already falls back to.
            transition = create_transition_dict(
                state=state_before,
                target_state=target_state,
                color=info["colour"],
                selection_mask=info["selection_mask"],
                action=action,
                reward=reward,
                next_state=next_state,
                done=done,
                info={
                    "step_distance_to_target": -1 if deviated else len(ideal_action_sequence) - step_idx,
                    "transition_type": "random",
                },
                canvas_size=canvas_size,
            )
            buffer.append(transition)

            # If this episode never deviated from the plan, env.step() must
            # reproduce exactly what generate_ideal_action_plan() computed
            # via apply_action() -- this is the one place that invariant can
            # silently break (e.g. a DSL primitive behaving differently
            # depending on how it's invoked) without either half erroring.
            if done and not deviated:
                assert np.array_equal(next_state, target_state), (
                    "Un-deviated plan finished without reaching the target: "
                    "env.step() disagrees with apply_action()'s plan simulation."
                )

            if len(buffer) % 500 == 0 or len(buffer) == buffer_size:
                print(f"[Mixed] {len(buffer)}/{buffer_size} transitions.\r", end="")

            if done:
                break

    print()
    return buffer


def save_buffer_to_pt(buffer: List[Dict[str, Any]], filepath: str) -> None:
    """Columnar torch save; schema matches earlier versions of this generator."""
    if not buffer:
        raise ValueError("Cannot save empty buffer")

    print(f"Preparing to save {len(buffer)} transitions to {filepath}...")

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

    for transition in buffer:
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

    torch.save(tensor_data, filepath)
    print(f"Successfully saved buffer with {len(buffer)} transitions to {filepath}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--config", default="buffer/factorized_buffer_config.yaml")
    parser.add_argument("--buffer-size", type=int, default=None)
    parser.add_argument("--out", default=None, help="output .pt path (default: buffer/data/<derived name>)")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    if args.buffer_size is not None:
        config["buffer_size"] = args.buffer_size

    if config["random_num_colors"] > ARC_MAX_COLOR:
        raise ValueError(
            f"random_num_colors must be <= {ARC_MAX_COLOR} (ARC palette constraint), "
            f"got {config['random_num_colors']}"
        )

    action_space = ARCActionSpace(preset=config["action_preset"], mode="factorized")
    rng = seed_everything(config.get("seed"), action_space)

    env = ARCEnv(
        challenges_json=config["challenges_json_path"],
        solutions_json=config["solutions_json_path"],
        action_space=action_space,
        canvas_size=config["canvas_size"],
        seed=config.get("seed"),
    )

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
    )

    if args.out is not None:
        filepath = Path(args.out)
        filepath.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = Path(__file__).resolve().parent / "data"
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"rb_{config['mode']}{config['buffer_size']}{config['canvas_size']}_{config['action_preset']}.pt"
        filepath = output_dir / filename

    save_buffer_to_pt(buffer, str(filepath))
    print(f"\nSample transition: shape={buffer[0]['shape']}, "
          f"num_colors={buffer[0]['num_colors_grid']}, "
          f"most_present={buffer[0]['most_present_color']}")


if __name__ == "__main__":
    main()
