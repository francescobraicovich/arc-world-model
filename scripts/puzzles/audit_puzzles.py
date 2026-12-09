#!/usr/bin/env python3
"""Which puzzles in data/puzzles.pt have a program of one or two actions that solves them?

    python scripts/puzzles/audit_puzzles.py --workers 16     # -> results/search/puzzle_audit.json

Exact and exhaustive (src/dreamer/search/puzzles.py:shortest_within_two). Records, per puzzle, 0 if
no program of at most two actions fits every example pair, else the length of the shortest that does.
A puzzle with 0 is hard in the sense the post means: shorter than its hidden program only in the
ways that need three or more actions.
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from src.dreamer.search.interpreter import load_dsl  # noqa: E402
from src.dreamer.search.puzzles import PUZZLE_FILE, shortest_within_two  # noqa: E402

_state = {}


def audit(job):
    """Workers load the puzzle file themselves: passing tensors between processes exhausts file handles."""
    depth, index, path = job
    if not _state:
        _state["run"], _ = load_dsl("arc3")
        _state["puzzles"] = torch.load(path, weights_only=False)
    return depth, index, shortest_within_two(_state["puzzles"][depth][index], _state["run"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--puzzle-file", default=PUZZLE_FILE)
    parser.add_argument("--out", default="results/search/puzzle_audit.json")
    args = parser.parse_args()
    puzzles = torch.load(args.puzzle_file, weights_only=False)
    jobs = [(d, i, args.puzzle_file) for d, ps in puzzles.items() if d != "candidates_tried" for i, _ in enumerate(ps)]
    report = {}
    with mp.Pool(args.workers) as pool:
        for depth, index, shortest in pool.imap_unordered(audit, jobs):
            report.setdefault(str(depth), {})[str(index)] = shortest
    report = {d: [v[str(i)] for i in range(len(v))] for d, v in sorted(report.items(), key=lambda kv: int(kv[0]))}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(report))
    for d, v in report.items():
        print(f"depth {d}: {sum(1 for x in v if x == 0)} of {len(v)} have no program of two actions or fewer")


if __name__ == "__main__":
    main()
