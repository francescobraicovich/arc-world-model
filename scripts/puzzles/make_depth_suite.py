#!/usr/bin/env python3
"""Build the depth-stratified puzzle suite of question B (src/dreamer/search/depth_suite.py; arc3 docs/project/plan.md 7.1).

    python scripts/puzzles/make_depth_suite.py --split val  --depths 4,5,6,7,8,9,10 --per-set 20 --workers 40 --arc-dir DIR
    python scripts/puzzles/make_depth_suite.py --split test ...
    python scripts/puzzles/make_depth_suite.py --split val --merge        # parts -> data/depth_suite_val.json

`val` is the calibration suite (validation sources: random, re-ARC, real ARC grids of validation tasks) on which every
choice is made; `test` is the reported suite (test sources and the ARC-1 evaluation set). For each source and depth the
candidates are tried in seed order and the first `--per-set` accepted are kept, so the suite does not depend on the
number of workers. Each (source, depth) is written to its own part file as soon as it is complete, and a complete part
is not rebuilt, so a stopped job resumes. Counts of every outcome (unbuilt, necessity, shortest, accepted) are kept.
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from src.dreamer.search import depth_suite as ds  # noqa: E402

SUITE_SEED = 20261116
_state = {}


def setup(split, arc_dir):
    _state["interp"] = ds.interpreter()
    _state["sources"] = ds.Sources(split, arc_dir)


def build(job):
    source, depth, index, split = job
    began = time.perf_counter()
    seed = [SUITE_SEED, ds.SPLIT_CODE[split], ds.SETS.index(source), depth, index]
    status, puzzle = ds.candidate(_state["interp"], _state["sources"], source, depth, seed)
    return index, status, (puzzle if status == "accepted" else None), time.perf_counter() - began, \
        (puzzle or {}).get("shortest")


def part_path(out, source, depth):
    return out.parent / "parts" / f"{out.stem}_{source}_depth{depth}.json"


def make(args):
    out = pathlib.Path(args.out or f"data/depth_suite_{args.split}.json")
    depths = [int(d) for d in args.depths.split(",")]
    sources = ds.SOURCES[args.split] if not args.sources else args.sources.split(",")
    with mp.Pool(args.workers, initializer=setup, initargs=(args.split, args.arc_dir)) as pool:
        for depth in depths:
            for source in sources:
                path = part_path(out, source, depth)
                if path.exists() and len(json.loads(path.read_text())["puzzles"]) == args.per_set:
                    continue
                began, index, kept = time.time(), 0, []
                counts = {"unbuilt": 0, "necessity": 0, "shortest": 0, "accepted": 0}
                shortest_found = {}
                cpu_seconds = 0.0
                while len(kept) < args.per_set and index < args.max_candidates:
                    jobs = [(source, depth, index + i, args.split) for i in range(args.workers)]
                    index += len(jobs)
                    for i, status, puzzle, seconds, shortest in pool.imap(build, jobs):
                        if len(kept) == args.per_set:
                            break                       # counted in seed order: the counts do not depend on the workers
                        counts[status] += 1
                        cpu_seconds += seconds
                        if shortest:
                            shortest_found[str(shortest)] = shortest_found.get(str(shortest), 0) + 1
                        if puzzle is not None:
                            kept.append(puzzle)
                tried = sum(counts.values())
                record = {"split": args.split, "source": source, "depth": depth, "per_set": args.per_set,
                          "counts": counts, "candidates": tried, "shortest_found": shortest_found,
                          "cpu_seconds": cpu_seconds, "seconds": time.time() - began, "puzzles": kept}
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(record))
                print(f"{args.split} {source} depth {depth}: {len(kept)}/{args.per_set} kept of {tried} candidates {counts} "
                      f"shortest {shortest_found} in {time.time() - began:.0f}s", flush=True)


def merge(args):
    out = pathlib.Path(args.out or f"data/depth_suite_{args.split}.json")
    depths = [int(d) for d in args.depths.split(",")]
    sources = ds.SOURCES[args.split] if not args.sources else args.sources.split(",")
    puzzles, strata = [], []
    for depth in depths:
        for source in sources:
            record = json.loads(part_path(out, source, depth).read_text())
            assert len(record["puzzles"]) == args.per_set, (source, depth, len(record["puzzles"]))
            for number, puzzle in enumerate(record["puzzles"]):
                puzzle["id"] = f"{args.split}-{source}-d{depth}-{number:02d}"
                puzzles.append(puzzle)
            strata.append({key: value for key, value in record.items() if key != "puzzles"})
    meta = {"suite_seed": SUITE_SEED, "split": args.split, "sources": list(sources), "depths": depths,
            "per_set": args.per_set, "examples": ds.EXAMPLES, "certified_shortest_above": ds.CERTIFIED_SHORTEST,
            "generator": "src/dreamer/search/depth_suite.py", "strata": strata}
    out.write_text(json.dumps({"meta": meta, "puzzles": puzzles}))
    print(f"wrote {out}: {len(puzzles)} puzzles")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, choices=sorted(ds.SOURCES))
    parser.add_argument("--depths", default="4,5,6,7,8,9,10")
    parser.add_argument("--sources", default="", help="a comma list, to build some sources only (default: all of the split)")
    parser.add_argument("--per-set", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=4000, help="give up on a stratum after this many")
    parser.add_argument("--arc-dir", default="data/arc1")
    parser.add_argument("--out", default=None)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    (merge if args.merge else make)(args)


if __name__ == "__main__":
    main()
