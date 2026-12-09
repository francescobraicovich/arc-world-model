#!/usr/bin/env python3
"""Step 8 diagnostic: the reward along each puzzle's hidden program, and whether A's tree found the puzzle.

    python scripts/report/hidden_path_rewards.py data/depth_suite_val.json runs/search_v2/val \
        --out runs/search_v2/hidden_path_rewards_val.json

For every puzzle: the step rewards of the hidden program (reward v1 summed over the three examples, as the tree scores
a child), the number of steps that do not raise the summed overlap, and the cumulative value at the end. Then, joined
with each arm's JSONL rows, the share of puzzles each arm solved by whether every hidden step is rewarded positively.

It also checks the tree's expansion code against the direct computation: at every parent on every hidden path,
`tree.NodeWorker.children_all` (the environment arm's expansion) must contain the next hidden state, with the same
summed reward as `tree.child_value`. The count of mismatches is printed and stored; it must be 0.
"""
import argparse
import collections
import glob
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dreamer.search import depth_suite as ds  # noqa: E402
from src.dreamer.search import tree  # noqa: E402


def path_rewards(interp, step_outcome, puzzle, worker=None):
    """Step rewards of the hidden program on the example grids (summed over examples), and the number of steps at
    which `worker.children_all` disagrees (next state missing, or a different reward)."""
    grids = [np.asarray(g, dtype=np.int8) for g in puzzle["inputs"]]
    outputs = [np.asarray(g, dtype=np.int8) for g in puzzle["outputs"]]
    if worker is not None:
        worker.set_outputs(outputs)
    rewards, mismatches = [], 0
    for action in puzzle["program"]:
        children = [interp.apply(g, interp.decode_index(int(action))) for g in grids]
        reward = tree.child_value(step_outcome, grids, children, outputs)
        rewards.append(reward)
        if worker is not None:
            expanded = {key: value for _, key, value in worker.children_all(ds.key_of(grids))[0]}
            mismatches += expanded.get(ds.key_of(children)) != reward
        grids = children
    assert all(ds.same(g, o) for g, o in zip(grids, outputs)), puzzle["id"]
    return rewards, mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite")
    parser.add_argument("runs", help="folder with <arm>.*.jsonl")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    interp = ds.interpreter()
    sys.path.insert(0, str(ds.arc3_path()))
    from reward import step_outcome
    puzzles = json.loads(pathlib.Path(args.suite).read_text())["puzzles"]
    arms = {}
    for path in sorted(glob.glob(str(pathlib.Path(args.runs) / "*.jsonl"))):
        arm = pathlib.Path(path).name.split(".")[0]
        for line in open(path):
            row = json.loads(line)
            arms.setdefault(arm, {})[row["id"]] = row
    worker = tree.NodeWorker()
    per_puzzle, mismatches, steps = [], 0, 0
    for puzzle in puzzles:
        rewards, wrong = path_rewards(interp, step_outcome, puzzle, worker)
        mismatches += wrong
        steps += len(rewards)
        per_puzzle.append({"id": puzzle["id"], "depth": puzzle["depth"], "source": puzzle["source"],
                           "rewards": rewards, "non_positive_steps": sum(r <= 0 for r in rewards),
                           "value": float(sum(rewards)),
                           "solved": {arm: rows[puzzle["id"]]["solved"] for arm, rows in arms.items()
                                      if puzzle["id"] in rows},
                           "found": {arm: rows[puzzle["id"]]["found"] for arm, rows in arms.items()
                                     if puzzle["id"] in rows}})
    table = collections.defaultdict(lambda: collections.Counter())
    for row in per_puzzle:
        group = "every step positive" if row["non_positive_steps"] == 0 else "some step not positive"
        table[group]["puzzles"] += 1
        for arm, solved in row["solved"].items():
            table[group][f"{arm} solved"] += int(solved)
            table[group][f"{arm} found"] += int(row["found"][arm])
    summary = {group: dict(counts) for group, counts in table.items()}
    summary["expansion_check"] = {"steps": steps, "mismatches": mismatches}
    pathlib.Path(args.out).write_text(json.dumps({"suite": args.suite, "summary": summary, "puzzles": per_puzzle}))
    print(json.dumps(summary, indent=1))
    by_depth = collections.defaultdict(list)
    for row in per_puzzle:
        by_depth[row["depth"]].append(row["non_positive_steps"] == 0)
    print("share of puzzles whose every hidden step is rewarded positively, by depth:",
          {d: round(float(np.mean(v)), 2) for d, v in sorted(by_depth.items())})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
