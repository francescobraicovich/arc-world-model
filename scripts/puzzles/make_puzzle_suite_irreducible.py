#!/usr/bin/env python3
"""Build the irreducible puzzle suite: hidden programs in which every step is needed, checked by search.

    python scripts/puzzles/make_puzzle_suite_irreducible.py generate --depths 5 --workers 16 --training-buffer data/rb_mixed100000010_default.pt
    python scripts/puzzles/make_puzzle_suite_irreducible.py merge                 # parts -> the four suite files and the statistics
    python scripts/puzzles/make_puzzle_suite_irreducible.py shortest-found --view 3

Why a second suite: in data/puzzle_suite.pt most solved deep puzzles are solved by three-action programs, because flips cancel
and recolourings overwrite earlier steps. Here, at generation, every step changes every grid, returns them to no earlier state and
leaves none a single colour (src/dreamer/search/puzzles.py:make_irreducible_candidate). A finished program is kept only if, on
its first three example pairs,
  (necessity)   deleting any single step stops it reproducing the examples;
  (exact)       no single action solves depth 2, and no program of at most two actions solves depth 3 and up;
  (minimality)  the exact beam (all 2,484 actions, width 8) with maximum depth hidden - 1 finds no program that fits the examples.
For depth 3 or less the exact filter already covers every shorter length, so the beam is run only from depth 4.
Each puzzle has five example pairs and a test input; the views keep the first 2, 3 or 5 pairs. The beam is evidence, not proof,
that no shorter program exists. The old suite and data/puzzles.pt are never touched.
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from make_puzzle_suite import buffer_grids, fill_shortest_found, training_overlap  # noqa: E402
from src.dreamer.search.interpreter import load_dsl  # noqa: E402
from src.dreamer.search.methods import interpreter_beam  # noqa: E402
from src.dreamer.search.puzzles import (colour_count, every_step_needed, fresh_grids, make_irreducible_candidate,  # noqa: E402
                                        shortest_within_two, truncated)

SUITE_SEED = 20261101  # not 0 (the training buffers) and not 20261026 (the first suite)
DEPTHS = (1, 2, 3, 4, 5, 6)
EXAMPLES = 5
PRIMARY = 3  # the filters are checked on this many example pairs
VIEWS = (2, 3, 5)
BASELINES = ("bfs", "best", "random_beam", "exact_beam")
POOL = 24  # fresh grids per candidate; its examples and test input are drawn from them
ARC3 = "arc3"
STEM = "data/puzzle_suite_irreducible"
MINIMALITY = "no shorter program found by the exact beam"
_cache = {}


def first_failed_filter(puzzle, run, beam=True):
    """The first filter the puzzle fails on the example pairs it shows ("necessity", "exact", "minimality"), else None."""
    depth = len(puzzle["program"])
    if not every_step_needed(puzzle, run):
        return "necessity"
    if depth >= 2 and shortest_within_two(puzzle, run, max_len=min(depth - 1, 2)):
        return "exact"
    if beam and depth >= 4 and interpreter_beam(puzzle, run, depth - 1)["found"]:
        return "minimality"
    return None


def build_candidate(depth, index, run):
    """One candidate from one seed, judged on three example pairs. Returns (status, survives_five, puzzle).

    status: "unbuilt", "necessity", "exact", "minimality" (the filter that rejected it) or "accepted".
    survives_five: for an accepted puzzle, whether it passes every filter on all five pairs; for one rejected by
    necessity or exact, whether it would pass those two on all five; otherwise None.
    """
    pool = fresh_grids(POOL, [SUITE_SEED, depth, index, 0], ARC3)
    puzzle = make_irreducible_candidate(pool, depth, [SUITE_SEED, depth, index, 1], run, EXAMPLES)
    if puzzle is None:
        return "unbuilt", None, None
    failed = first_failed_filter(truncated(puzzle, PRIMARY), run)
    if failed is None:
        return "accepted", first_failed_filter(puzzle, run) is None, puzzle
    if failed in ("necessity", "exact"):
        return failed, first_failed_filter(puzzle, run, beam=False) is None, None
    return failed, None, None


def candidate(job):
    """Workers load the DSL themselves and return numpy arrays: tensors passed between processes exhaust file handles."""
    depth, index = job
    if not _cache:
        torch.set_num_threads(1)
        _cache["run"], _ = load_dsl(ARC3)
    status, survives_five, puzzle = build_candidate(depth, index, _cache["run"])
    if puzzle is not None:
        puzzle = {key: value.numpy() if torch.is_tensor(value) else value for key, value in puzzle.items()}
    return status, survives_five, puzzle


def part_file(depth):
    return pathlib.Path(f"{STEM}_depth{depth}.pt")


def generate(args):
    depths = [int(d) for d in args.depths.split(",")]
    statistics = {}
    with mp.Pool(args.workers) as pool:
        for depth in depths:
            count = {key: 0 for key in ("candidates", "unbuilt", "necessity", "exact", "minimality", "accepted",
                                        "accepted_pass_all_filters_on_five", "rejected_pass_necessity_and_exact_on_five")}
            kept, index = [], 0
            while len(kept) < args.count:
                batch = [(depth, index + i) for i in range(args.workers * 8)]
                index += len(batch)
                for status, survives_five, puzzle in pool.imap(candidate, batch):
                    if len(kept) == args.count:
                        break  # candidates are counted in seed order, so the statistics do not depend on the worker count
                    count["candidates"] += 1
                    count[status] += 1
                    if status == "accepted":
                        count["accepted_pass_all_filters_on_five"] += bool(survives_five)
                        kept.append({**{k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in puzzle.items()},
                                     "minimality": MINIMALITY, "train_overlap": None, "shortest_found": None})
                    elif status in ("necessity", "exact"):
                        count["rejected_pass_necessity_and_exact_on_five"] += bool(survives_five)
                print(f"depth {depth}: {len(kept)}/{args.count} kept of {count['candidates']} candidates", flush=True)
            if args.training_buffer:
                grids = buffer_grids(args.training_buffer)
                for puzzle in kept:
                    puzzle["train_overlap"] = training_overlap(puzzle, grids)
            count["start_grids"] = (EXAMPLES + 1) * len(kept)
            count["start_grids_in_training_buffer"] = sum(p["train_overlap"] or 0 for p in kept)
            count["puzzles_with_a_single_colour_grid"] = sum(
                any(colour_count(g) < 2 for g in (*p["inputs"], *p["outputs"], p["test_input"], p["test_output"])) for p in kept)
            statistics[depth] = count
            torch.save(kept, part_file(depth))
            part_file(depth).with_suffix(".json").write_text(json.dumps(count, indent=1))
    print(json.dumps(statistics, indent=1))


def view_file(examples):
    return pathlib.Path(f"{STEM}_examples{examples}.pt")


def merge(args):
    depths = [int(d) for d in args.depths.split(",")]
    parts = {d: torch.load(part_file(d), weights_only=False) for d in depths}
    counts = {d: json.loads(part_file(d).with_suffix(".json").read_text()) for d in depths}
    for examples in VIEWS:
        suite = {d: [truncated(p, examples) for p in parts[d]] for d in depths}
        suite["candidates_tried"] = {d: counts[d]["candidates"] for d in depths}
        torch.save(suite, view_file(examples))
    total = lambda key: sum(counts[d][key] for d in depths)  # noqa: E731
    statistics = {
        "seed": SUITE_SEED, "examples": EXAMPLES, "filters_checked_on_first": PRIMARY, "views": list(VIEWS), "pool_per_candidate": POOL,
        "minimality_caveat": ("`minimality` is evidence, not proof: the exact beam (width 8, all 2,484 actions, maximum depth hidden - 1) "
                              "found no program that fits the first three pairs. It is run from hidden depth 4; for depth 3 or less the "
                              "exact filter (no single action at depth 2, no program of two actions or fewer at depth 3) is exhaustive."),
        "single_colour_rule": "every step leaves every example, and the test input's grid, with at least two colours; start grids too",
        "per_depth": counts,
        "start_grids_in_training_buffer": total("start_grids_in_training_buffer"), "start_grids": total("start_grids"),
    }
    pathlib.Path(f"{STEM}.json").write_text(json.dumps(statistics, indent=1))
    print(json.dumps(statistics, indent=1))


def shortest_found(args):
    path = view_file(args.view)
    suite = torch.load(path, weights_only=False)
    prefix = "puzzle_suite_irreducible" + ("" if args.view == PRIMARY else f"_examples{args.view}")
    reports = {name: json.loads(pathlib.Path(f"runs/post2/{prefix}_{name}.json").read_text()) for name in args.baselines.split(",")}
    fill_shortest_found(suite, reports)
    torch.save(suite, path)
    for depth, puzzles in suite.items():
        if depth == "candidates_tried":
            continue
        counts = {}
        for puzzle in puzzles:
            counts[puzzle["shortest_found"]] = counts.get(puzzle["shortest_found"], 0) + 1
        print(f"view {args.view}, hidden depth {depth}: shortest found -> " + ", ".join(
            f"{'not found' if k is None else k}: {counts[k]}" for k in sorted(counts, key=lambda k: (k is None, k))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("generate", help="one part file per depth: data/puzzle_suite_irreducible_depth<d>.pt")
    make.add_argument("--depths", default=",".join(str(d) for d in DEPTHS))
    make.add_argument("--count", type=int, default=100, help="puzzles per depth")
    make.add_argument("--workers", type=int, default=4)
    make.add_argument("--training-buffer", default=None, help="count start grids that occur in this buffer's states")
    join = commands.add_parser("merge")
    join.add_argument("--depths", default=",".join(str(d) for d in DEPTHS))
    fill = commands.add_parser("shortest-found", help="fill `shortest_found` of one view from its baseline results")
    fill.add_argument("--view", type=int, default=PRIMARY, choices=VIEWS)
    fill.add_argument("--baselines", default=",".join(BASELINES), help="reads runs/post2/puzzle_suite_irreducible[_examples<n>]_<name>.json")
    args = parser.parse_args()
    {"generate": generate, "merge": merge, "shortest-found": shortest_found}[args.command](args)


if __name__ == "__main__":
    main()
