#!/usr/bin/env python3
"""How fast the environment arm expands nodes on this machine, against the number of worker processes.

    python scripts/search/benchmark_environment.py data/depth_suite_val.json --workers 1,4,8,16,32 --nodes 600 \
        --out runs/search_v2/benchmark_environment_<host>.json

On the deepest calibration puzzles (which a short search does not solve, so every run expands the same number of nodes),
arm A's best-first search runs for `--nodes` nodes per worker count, and the nodes expanded per second of wall-clock are
reported, with the summed CPU seconds of the workers. Used once, before calibration, to choose the CPU node type for A
(arc3 docs/project/decisions.md, "Steps 8 and 9"). Calibration puzzles only.
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from src.dreamer.search import depth_suite as ds  # noqa: E402
from src.dreamer.search import tree  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite")
    parser.add_argument("--workers", default="1,4,8,16,32")
    parser.add_argument("--nodes", type=int, default=600)
    parser.add_argument("--puzzles", type=int, default=3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    suite = ds.load_suite(args.suite)
    deepest = max(p["depth"] for p in suite)
    puzzles = [p for p in suite if p["depth"] == deepest]
    by_source = {}
    for p in puzzles:
        by_source.setdefault(p["source"], []).append(p)
    chosen = [group[i] for i in range(args.puzzles) for group in by_source.values() if i < len(group)][:args.puzzles * 3]
    report = {"hardware": tree.hardware(), "nodes": args.nodes, "puzzles": [p["id"] for p in chosen], "runs": []}
    for workers in [int(w) for w in args.workers.split(",")]:
        pool = tree.Pool(workers)
        for p in chosen:
            pool.set_outputs(p["outputs"])
            cpu = time.process_time()
            result = tree.best_first(p, tree.environment_expander(pool), lambda program: False, seconds=600,
                                     max_nodes=args.nodes)
            row = {"workers": workers, "id": p["id"], "source": p["source"], "found": result.found,
                   **{k: result.final[k] for k in ("seconds", "nodes_expanded", "children", "interpreter_runs")},
                   "main_cpu_seconds": time.process_time() - cpu}
            row["nodes_per_second"] = row["nodes_expanded"] / row["seconds"]
            report["runs"].append(row)
            print(f"workers {workers:3d} {p['id']}: {row['nodes_per_second']:.0f} nodes/s "
                  f"({row['nodes_expanded']} nodes, {row['children'] / max(1, row['nodes_expanded']):.0f} children a node, "
                  f"main process {row['main_cpu_seconds']:.1f} of {row['seconds']:.1f} s)", flush=True)
        pool.close()
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
