#!/usr/bin/env python3
"""Step 8 diagnostic: the length of each hidden program after taking every one- and two-action shortcut between its own
states (`src/dreamer/search/shortcuts.py`), an upper bound on the true distance that uses no search arm.

    python scripts/puzzles/shortcut_lengths.py data/depth_suite_val.json --workers 8 \
        --out runs/search_v2/shortcut_lengths_val.json

Every reduced program is replayed on the example grids before it is written; a failure stops the script.
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import platform
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dreamer.search import depth_suite as ds  # noqa: E402
from src.dreamer.search import shortcuts  # noqa: E402

_interp = None


def _one(puzzle):
    global _interp
    if _interp is None:
        _interp = ds.interpreter()
    began = time.perf_counter()
    program, found = shortcuts.reduce_program(_interp, puzzle)
    inputs = [np.asarray(g, np.int8) for g in puzzle["inputs"]]
    outputs = [np.asarray(g, np.int8) for g in puzzle["outputs"]]
    replays = all(ds.same(ds.run_program(_interp, program, g), o) for g, o in zip(inputs, outputs))
    test = ds.run_program(_interp, program, np.asarray(puzzle["test_input"], np.int8))
    return {"id": puzzle["id"], "source": puzzle["source"], "depth": puzzle["depth"], "reduced": program,
            "reduced_length": len(program), "replays": bool(replays),
            "test_passes": bool(test is not None and ds.same(test, np.asarray(puzzle["test_output"], np.int8))),
            "shortcuts": sum(len(v) for v in found.values()), "seconds": time.perf_counter() - began}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ids", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    puzzles = json.loads(pathlib.Path(args.suite).read_text())["puzzles"]
    if args.ids:
        wanted = set(args.ids.split(","))
        puzzles = [p for p in puzzles if p["id"] in wanted]
    began = time.perf_counter()
    rows = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, row in enumerate(pool.imap_unordered(_one, puzzles), 1):
            if not row["replays"]:
                raise SystemExit(f"{row['id']}: the reduced program does not reproduce the examples")
            rows.append(row)
            print(f"[{k}/{len(puzzles)}] {row['id']}: {row['depth']} -> {row['reduced_length']} "
                  f"({row['shortcuts']} shortcuts, {row['seconds']:.0f}s)", flush=True)
    rows.sort(key=lambda r: r["id"])
    pathlib.Path(args.out).write_text(json.dumps({
        "suite": args.suite, "cpu": platform.processor() or platform.machine(), "workers": args.workers,
        "seconds": time.perf_counter() - began, "rows": rows}))
    print(f"wrote {args.out} in {time.perf_counter() - began:.0f}s")


if __name__ == "__main__":
    main()
