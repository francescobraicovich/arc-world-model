#!/usr/bin/env python3
"""Build the fixed puzzle set every search method is scored on: data/puzzles.pt.

    python scripts/puzzles/make_puzzles.py --depths 1,2,3,4,5,6,7,8 --count 20 --workers 8

A hidden program of depth d is kept only if no program of at most two actions reproduces its
examples (depth 1: always kept; depth 2: kept if no single action does). Without that, deep
puzzles turn out to be short ones in disguise: most random compositions collapse into one or two
actions, and an exhaustive search at depth 2 solves them. The file records how many candidates
were tried per depth, so the filter's pass rate is on the record.
"""
import argparse
import multiprocessing as mp
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from src.dreamer.search.interpreter import load_dsl  # noqa: E402
from src.dreamer.search.puzzles import PUZZLE_FILE, make_puzzles, shortest_within_two, start_grids  # noqa: E402

ARC3 = "arc3"
_cache = {}


def candidate(job):
    depth, seed = job
    if not _cache:
        _cache["run"], _ = load_dsl(ARC3)
        _cache["states"] = start_grids()
    run, states = _cache["run"], _cache["states"]
    found = make_puzzles(states, depth, 1, seed, run)
    if not found:
        return depth, seed, None
    puzzle = found[0]
    if depth >= 2 and shortest_within_two(puzzle, run, max_len=min(depth - 1, 2)):
        return depth, seed, None
    return depth, seed, puzzle


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depths", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default=PUZZLE_FILE)
    args = parser.parse_args()
    depths = [int(d) for d in args.depths.split(",")]
    result, tried = {d: [] for d in depths}, {d: 0 for d in depths}
    with mp.Pool(args.workers) as pool:
        for depth in depths:
            seed = 10_000 * depth
            while len(result[depth]) < args.count:
                batch = [(depth, seed + i) for i in range(args.workers * 2)]
                seed += len(batch)
                for _, _, puzzle in pool.imap(candidate, batch):
                    tried[depth] += 1
                    if puzzle is not None and len(result[depth]) < args.count:
                        result[depth].append(puzzle)
                print(f"depth {depth}: {len(result[depth])}/{args.count} kept of {tried[depth]} tried", flush=True)
    result["candidates_tried"] = tried
    torch.save(result, args.out)


if __name__ == "__main__":
    main()
