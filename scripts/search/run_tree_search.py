#!/usr/bin/env python3
"""Run one arm of question B on a depth suite: batched best-first (src/dreamer/search/tree.py), one puzzle at a time.

    python scripts/search/run_tree_search.py data/depth_suite_val.json --arm environment --workers 40 --seconds 60 \
        --out runs/search_v2/calibration/environment.jsonl
    python scripts/search/run_tree_search.py data/depth_suite_test.json --arm gradient --run-dir runs/v2/reward_head_... \
        --restarts 16 --steps 5 --workers 16 --seconds 60 --out runs/search_v2/test/gradient.jsonl

Arms: `environment` (A: every action in the interpreter), `floor` (K random actions per node), `gradient` (B),
`control` (B with the cross-entropy objective), `scored` (C). Each puzzle is searched with the same wall-clock cap; the
clock starts when the search starts (pools and the network are loaded once, before). One JSON line per puzzle is
appended to `--out`, and puzzles already in it are skipped, so a stopped job resumes. `--shard i/n` takes every n-th
puzzle from the i-th, to spread a suite over several jobs.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from src.dreamer.search import depth_suite as ds  # noqa: E402
from src.dreamer.search import tree  # noqa: E402

ARMS = ("environment", "floor", "gradient", "control", "scored")


def select(puzzles, args):
    if args.depths:
        keep = {int(d) for d in args.depths.split(",")}
        puzzles = [p for p in puzzles if p["depth"] in keep]
    if args.ids:
        keep = set(args.ids.split(","))
        puzzles = [p for p in puzzles if p["id"] in keep]
    if args.shard:
        index, count = (int(x) for x in args.shard.split("/"))
        puzzles = puzzles[index::count]
    return puzzles


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite")
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--batch", type=int, default=tree.BATCH)
    parser.add_argument("--depth-cap", type=int, default=16)
    parser.add_argument("--count", type=int, default=16, help="K: distinct useful children per node (B, C, floor)")
    parser.add_argument("--run-dir", default=None, help="the network (B, C, control)")
    parser.add_argument("--restarts", type=int, default=16, help="registered: 16 (decisions.md, steps 8 and 9)")
    parser.add_argument("--steps", type=int, default=5, help="registered: 5")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--depths", default="")
    parser.add_argument("--ids", default="")
    parser.add_argument("--shard", default="")
    args = parser.parse_args()

    suite = json.loads(pathlib.Path(args.suite).read_text())
    puzzles = select(suite["puzzles"], args)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines() if line.strip()}
    todo = [p for p in puzzles if p["id"] not in done]
    print(f"{args.arm}: {len(todo)} of {len(puzzles)} puzzles to search ({len(done)} already in {out})", flush=True)
    if not todo:
        return

    pool = tree.Pool(args.workers)
    worker = tree.NodeWorker()
    scorer, settings = None, None
    if args.arm in ("gradient", "control", "scored"):
        import torch
        from src.dreamer.search import network_arms as na
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        scorer = na.load_search_model(args.run_dir, device)
        settings = na.GradientSettings(args.restarts, args.steps, args.learning_rate,
                                       "cross_entropy" if args.arm == "control" else "reward")
    meta = {"arm": args.arm, "suite": args.suite, "seconds_cap": args.seconds, "batch": args.batch,
            "depth_cap": args.depth_cap, "count": args.count, "workers": args.workers,
            "run_dir": args.run_dir, "settings": None if settings is None else settings.__dict__, "hardware": tree.hardware()}
    print(json.dumps(meta), flush=True)

    for number, raw in enumerate(todo):
        puzzle = ds.as_arrays(raw)
        pool.set_outputs(puzzle["outputs"])
        seed = raw["seed"]
        if args.arm == "environment":
            expand = tree.environment_expander(pool)
        elif args.arm == "floor":
            expand = tree.ordered_expander(pool, tree.random_order(seed, worker.interp.num_actions), args.count)
        else:
            from src.dreamer.search import network_arms as na
            scorer.set_outputs(puzzle["outputs"])
            na.synchronise(scorer.device)
            order_of = na.scored_order_of(scorer) if args.arm == "scored" else na.gradient_order_of(scorer, seed, settings)
            expand = tree.ordered_expander(pool, order_of, args.count)
        test = lambda program: worker.test_passes(program, puzzle["test_input"], puzzle["test_output"])  # noqa: E731
        result = tree.best_first(puzzle, expand, test, seconds=args.seconds, depth_cap=args.depth_cap,
                                 batch=args.batch, max_nodes=args.max_nodes)
        row = {"id": raw["id"], "source": raw["source"], "depth": raw["depth"], **result.as_dict(), "meta": meta}
        with out.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        at = result.at_found or result.final
        print(f"[{number + 1}/{len(todo)}] {raw['id']}: found {result.found} solved {result.solved} "
              f"in {at['seconds']:.2f}s, {at['nodes_expanded']} nodes, {at['interpreter_runs']} runs, "
              f"{at['network_passes']} passes ({result.stopped})", flush=True)
    pool.close()


if __name__ == "__main__":
    main()
