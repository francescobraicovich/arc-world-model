#!/usr/bin/env python3
"""Build data/puzzle_suite.pt, a multi-step puzzle suite whose hidden depth is checked, and complete it after the baselines.

    python scripts/puzzles/make_puzzle_suite.py generate --workers 16 --training-buffer data/rb_mixed100000010_default.pt
    python scripts/puzzles/make_puzzle_suite.py shortest-found      # after the baselines: fills `shortest_found`

Differences from data/puzzles.pt (scripts/puzzles/make_puzzles.py), which this never touches:
  - start grids are drawn fresh with arc3's own sampler (src/dreamer/search/puzzles.py:fresh_grids), with a
    seed no training buffer used, instead of being taken from the validation split of the 200k buffer;
  - hidden depth 1 to 6, 50 puzzles per depth, filtered exactly: depth 2 is not solved by any single action,
    depth 3 and up by no program of two actions or fewer (shortest_within_two);
  - each puzzle records how many of its start grids occur in the training buffer's states, and, once the
    baselines have run, `shortest_found`: the length of the shortest program any of them found.
Hidden programs of depth 4 and up can still collapse onto a shorter one that is longer than two actions;
`shortest_found` is how the results are reported by what the puzzle really needs.
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.dreamer.search.interpreter import load_dsl  # noqa: E402
from src.dreamer.search.puzzles import EXAMPLES, fresh_grids, make_puzzles, shortest_within_two  # noqa: E402

SUITE_FILE = "data/puzzle_suite.pt"
SUITE_SEED = 20261026  # the training buffers use seed 0
DEPTHS = (1, 2, 3, 4, 5, 6)
BASELINES = ("bfs", "best", "random_beam", "exact_beam")
POOL = 16  # fresh grids per candidate; its example and test grids are drawn from them
ARC3 = "arc3"
_cache = {}


def build_candidate(depth, index, run):
    """One candidate from one seed: ("unbuilt" | "rejected" | "accepted", puzzle or None). Depends only on its arguments."""
    pool = fresh_grids(POOL, [SUITE_SEED, depth, index, 0], ARC3)

    def distinct_starts(puzzle):
        grids = [*puzzle["inputs"], puzzle["test_input"]]
        return len({g.numpy().tobytes() for g in grids}) == len(grids)

    found = make_puzzles(pool, depth, 1, [SUITE_SEED, depth, index, 1], run, keep=distinct_starts)
    if not found:
        return "unbuilt", None
    if depth >= 2 and shortest_within_two(found[0], run, max_len=min(depth - 1, 2)):
        return "rejected", None
    return "accepted", found[0]


def candidate(job):
    """Workers load the DSL themselves and return numpy arrays: tensors passed between processes exhaust file handles."""
    depth, index = job
    if not _cache:
        torch.set_num_threads(1)
        _cache["run"], _ = load_dsl(ARC3)
    status, puzzle = build_candidate(depth, index, _cache["run"])
    if puzzle is not None:
        puzzle = {key: value.numpy() if torch.is_tensor(value) else value for key, value in puzzle.items()}
    return status, puzzle


def buffer_grids(path):
    """The set of every padded grid (as bytes) that occurs as a state or next state in a training buffer."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    grids = set()
    for key in ("state", "next_state"):
        grids.update(row.tobytes() for row in data[key].numpy().astype(np.int8).reshape(len(data[key]), -1))
    return grids


def training_overlap(puzzle, grids):
    """How many of a puzzle's start grids (examples and test input) occur in `grids`."""
    starts = [*puzzle["inputs"], puzzle["test_input"]]
    return sum(g.numpy().astype(np.int8).tobytes() in grids for g in starts)


def generate(args):
    depths = [int(d) for d in args.depths.split(",")]
    tried = {d: 0 for d in depths}
    unbuilt = {d: 0 for d in depths}
    suite = {d: [] for d in depths}
    with mp.Pool(args.workers) as pool:
        for depth in depths:
            index = 0
            while len(suite[depth]) < args.count:
                batch = [(depth, index + i) for i in range(args.workers * 8)]
                index += len(batch)
                for status, puzzle in pool.imap(candidate, batch):
                    if len(suite[depth]) == args.count:
                        break  # candidates are counted in seed order, so the statistics do not depend on the worker count
                    tried[depth] += 1
                    unbuilt[depth] += status == "unbuilt"
                    if puzzle is not None:
                        suite[depth].append({**{key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                                                for key, value in puzzle.items()},
                                             "train_overlap": None, "shortest_found": None})
                print(f"depth {depth}: {len(suite[depth])}/{args.count} kept of {tried[depth]} candidates", flush=True)
            torch.save({**suite, "candidates_tried": tried}, args.out)  # a failure later keeps the depths done so far
    suite["candidates_tried"] = tried
    if args.training_buffer:
        grids = buffer_grids(args.training_buffer)
        for depth in depths:
            for puzzle in suite[depth]:
                puzzle["train_overlap"] = training_overlap(puzzle, grids)
        torch.save(suite, args.out)
    statistics = {"seed": SUITE_SEED, "examples": EXAMPLES, "training_buffer": args.training_buffer,
                  "per_depth": {d: {"candidates": tried[d], "program_not_built": unbuilt[d], "accepted": len(suite[d]),
                                    "rejected_by_filter": tried[d] - unbuilt[d] - len(suite[d]),
                                    "start_grids_in_training_buffer": sum(p["train_overlap"] or 0 for p in suite[d]),
                                    "start_grids": (EXAMPLES + 1) * len(suite[d])} for d in depths}}
    pathlib.Path(args.out).with_suffix(".json").write_text(json.dumps(statistics, indent=1))
    print(json.dumps(statistics["per_depth"], indent=1))


def fill_shortest_found(suite, reports):
    """Set puzzle["shortest_found"] to the shortest `found_length` any report has for it (None if none found one)."""
    for depth, puzzles in suite.items():
        if depth == "candidates_tried":
            continue
        for index, puzzle in enumerate(puzzles):
            lengths = [r[f"{name}_depth{depth}"]["per_puzzle"][index]["found_length"]
                       for name, r in reports.items() if f"{name}_depth{depth}" in r]
            lengths = [n for n in lengths if n is not None]
            puzzle["shortest_found"] = min(lengths) if lengths else None
    return suite


def report_shortest_found(args):
    suite = torch.load(args.suite, weights_only=False)
    reports = {name: json.loads(pathlib.Path(f"runs/post2/puzzle_suite_{name}.json").read_text()) for name in args.baselines.split(",")}
    fill_shortest_found(suite, reports)
    torch.save(suite, args.suite)
    for depth, puzzles in suite.items():
        if depth == "candidates_tried":
            continue
        counts = {}
        for puzzle in puzzles:
            counts[puzzle["shortest_found"]] = counts.get(puzzle["shortest_found"], 0) + 1
        print(f"hidden depth {depth}: shortest found -> " + ", ".join(
            f"{'not found' if k is None else k}: {counts[k]}" for k in sorted(counts, key=lambda k: (k is None, k))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("generate")
    make.add_argument("--depths", default=",".join(str(d) for d in DEPTHS))
    make.add_argument("--count", type=int, default=50, help="puzzles per depth")
    make.add_argument("--workers", type=int, default=4)
    make.add_argument("--training-buffer", default=None, help="count start grids that occur in this buffer's states")
    make.add_argument("--out", default=SUITE_FILE)
    fill = commands.add_parser("shortest-found")
    fill.add_argument("--suite", default=SUITE_FILE)
    fill.add_argument("--baselines", default=",".join(BASELINES), help="reads runs/post2/puzzle_suite_<name>.json")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args)
    else:
        report_shortest_found(args)


if __name__ == "__main__":
    main()
