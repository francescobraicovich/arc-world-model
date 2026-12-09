"""
Convert generated ARC challenge JSON (+ solutions) into a .pt file.

challenge_generator.py writes ARC-standard JSON (variable-sized grids,
variable number of train examples per challenge). This pads every grid to
(canvas_size, canvas_size) with -1 (dsl/utils/padding.py's convention,
already used by every replay buffer .pt in this repo) and pads the train
examples per challenge up to MAX_EXAMPLES, so the whole set becomes a
handful of fixed-shape tensors.

Usage:
    python buffer/challenges_to_pt.py
    python buffer/challenges_to_pt.py --canvas-size 4 --data-dir buffer/data

Output (next to the source JSON, same basename):
    buffer/data/training-challenges.pt
    buffer/data/test-challenges.pt
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dsl.utils.padding import pad_grid
from buffer.challenge_generator import MAX_EXAMPLES

PADDING_VALUE = -1


def convert_challenges_to_pt(
    challenges: Dict[str, Any],
    solutions: Dict[str, Any],
    canvas_size: int,
    max_examples: int = MAX_EXAMPLES,
) -> Dict[str, Any]:
    """
    Build the columnar tensor dict for one challenge set.

    train_inputs/train_outputs: (N, max_examples, canvas_size, canvas_size),
        -1 both for out-of-grid padding and for unused example slots.
    num_train_examples: (N,) -- how many of those max_examples slots are real.
    test_input/solution: (N, canvas_size, canvas_size).
    keys: list[str], challenge key per row (kept as a list, like
        'transition_type' in the replay buffer .pt files -- torch doesn't
        handle strings as tensors).
    """
    keys = list(challenges.keys())
    n = len(keys)

    train_inputs = np.full((n, max_examples, canvas_size, canvas_size), PADDING_VALUE, dtype=np.int8)
    train_outputs = np.full((n, max_examples, canvas_size, canvas_size), PADDING_VALUE, dtype=np.int8)
    num_train_examples = np.zeros(n, dtype=np.int64)
    test_input = np.full((n, canvas_size, canvas_size), PADDING_VALUE, dtype=np.int8)
    solution = np.full((n, canvas_size, canvas_size), PADDING_VALUE, dtype=np.int8)

    for row, key in enumerate(keys):
        challenge = challenges[key]
        train_examples = challenge["train"]
        if len(train_examples) > max_examples:
            raise ValueError(
                f"Challenge {key!r} has {len(train_examples)} train examples, "
                f"more than max_examples={max_examples}"
            )
        num_train_examples[row] = len(train_examples)

        for ex_idx, example in enumerate(train_examples):
            inp = np.array(example["input"], dtype=np.int8)
            out = np.array(example["output"], dtype=np.int8)
            train_inputs[row, ex_idx] = pad_grid(inp, (canvas_size, canvas_size), fill_val=PADDING_VALUE)
            train_outputs[row, ex_idx] = pad_grid(out, (canvas_size, canvas_size), fill_val=PADDING_VALUE)

        test_grid = np.array(challenge["test"][0]["input"], dtype=np.int8)
        test_input[row] = pad_grid(test_grid, (canvas_size, canvas_size), fill_val=PADDING_VALUE)

        sol_grid = np.array(solutions[key][0], dtype=np.int8)
        solution[row] = pad_grid(sol_grid, (canvas_size, canvas_size), fill_val=PADDING_VALUE)

    return {
        "keys": keys,
        "train_inputs": torch.from_numpy(train_inputs),
        "train_outputs": torch.from_numpy(train_outputs),
        "num_train_examples": torch.from_numpy(num_train_examples),
        "test_input": torch.from_numpy(test_input),
        "solution": torch.from_numpy(solution),
    }


def convert_file_pair(challenges_path: Path, solutions_path: Path, canvas_size: int) -> Path:
    with open(challenges_path) as f:
        challenges = json.load(f)
    with open(solutions_path) as f:
        solutions = json.load(f)

    if not challenges:
        raise ValueError(f"{challenges_path} contains no challenges")

    # pad_grid() itself raises a clear ValueError on any grid larger than
    # canvas_size (e.g. --canvas-size not matching how these were generated).
    data = convert_challenges_to_pt(challenges, solutions, canvas_size)
    out_path = challenges_path.with_suffix(".pt")
    torch.save(data, out_path)
    print(f"Saved {out_path}  ({len(data['keys'])} challenges)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="buffer/data", help="Directory containing the challenge JSON files")
    parser.add_argument("--canvas-size", type=int, default=4, help="Must match the canvas_size used to generate the challenges")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    pairs = [
        ("training-challenges.json", "training-solutions.json"),
        ("test-challenges.json", "test-solutions.json"),
    ]
    for challenges_name, solutions_name in pairs:
        challenges_path = data_dir / challenges_name
        solutions_path = data_dir / solutions_name
        if not challenges_path.exists():
            print(f"Skipping {challenges_path} (not found)")
            continue
        convert_file_pair(challenges_path, solutions_path, args.canvas_size)


if __name__ == "__main__":
    main()
