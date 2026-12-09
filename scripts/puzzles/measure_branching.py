#!/usr/bin/env python3
"""Before the depth suite is fixed: how many distinct useful children a search node has, and how deep the generator goes.

    python scripts/puzzles/measure_branching.py --arc-dir <ARC-1 json folder> --workers 10 --out runs/search_v2/branching.json

Validation sources only (random grids with the validation seed, re-ARC validation tasks, real grids of the validation
training tasks), so nothing here is measured on a reported set (arc3 docs/project/plan.md 7.1). Three measurements:

1. start nodes: per source, `--starts` draws of three example grids; for one grid and for the node of three grids, the
   actions that raise, change nothing, make a grid one colour, and the distinct useful children. Seconds per full
   expansion of one grid on one core, by arc3's naive `apply` (one action at a time) and by the cached `apply_all`.
2. the generator: per source and depth in `--depths`, `--candidates` hidden programs (no shortest-program check) and how
   many are built and pass the necessity filter, and the distinct useful children along each hidden path.
3. the exact check: seconds of `shortest_program` (no program of three actions or fewer) on `--timed` accepted
   candidates per source at depth 4, and the joint states it enumerates at depths 1 and 2.
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from src.dreamer.search import depth_suite as ds  # noqa: E402

SEED = 20261115
_state = {}


def worker_setup(arc_dir):
    _state["interp"] = ds.interpreter()
    _state["sources"] = ds.Sources("val", arc_dir)


def start_node(job):
    source, index = job
    interp, sources = _state["interp"], _state["sources"]
    grids, task = sources.draw(source, [SEED, 0, ds.SETS.index(source), index])
    began = time.perf_counter()
    naive = [interp.apply(grids[0], interp.decode_index(a)) for a in range(interp.num_actions)]
    naive_seconds = time.perf_counter() - began
    began = time.perf_counter()
    cached = interp.apply_all(grids[0])
    cached_seconds = time.perf_counter() - began
    assert all((a is None) == (b is None) and (a is None or a.tobytes() == b.tobytes()) for a, b in zip(naive, cached))
    return {"source": source, "task": task, "one_grid": ds.useful_children(interp, grids[:1]),
            "node": ds.useful_children(interp, grids[:ds.EXAMPLES]), "cells": int(grids[0].size),
            "naive_seconds": naive_seconds, "cached_seconds": cached_seconds}


def generator(job):
    source, depth, index, certify = job
    interp, sources = _state["interp"], _state["sources"]
    began = time.perf_counter()
    status, puzzle = ds.candidate(interp, sources, source, depth, [SEED, 1, ds.SETS.index(source), depth, index],
                                  certify=certify)
    out = {"source": source, "depth": depth, "status": status, "seconds": time.perf_counter() - began}
    if puzzle is not None:
        out["path_useful_children"] = puzzle["path_useful_children"]
        out["joint_states_by_depth"] = puzzle.get("joint_states_by_depth")
        out["shortest"] = puzzle.get("shortest")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arc-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--starts", type=int, default=60)
    parser.add_argument("--depths", default="4,5,6,7,8,9,10,11,12,13,14")
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--timed", type=int, default=6)
    parser.add_argument("--out", default="runs/search_v2/branching.json")
    args = parser.parse_args()
    sources = ds.SOURCES["val"]
    depths = [int(d) for d in args.depths.split(",")]
    report = {"seed": SEED, "split": "val", "sources": list(sources), "examples": ds.EXAMPLES,
              "arguments": vars(args), "cpu": cpu_name()}
    began = time.time()
    with mp.Pool(args.workers, initializer=worker_setup, initargs=(args.arc_dir,)) as pool:
        report["start_nodes"] = pool.map(start_node, [(s, i) for s in sources for i in range(args.starts)])
        print(f"start nodes done at {time.time() - began:.0f}s", flush=True)
        report["generator"] = pool.map(generator, [(s, d, i, False) for s in sources for d in depths
                                                   for i in range(args.candidates)])
        print(f"generator done at {time.time() - began:.0f}s", flush=True)
        timed = pool.map(generator, [(s, 4, 1000 + i, True) for s in sources for i in range(args.timed)])
        report["certified"] = timed
    report["seconds"] = time.time() - began
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1))
    summarise(report)
    print(f"wrote {path} in {report['seconds']:.0f}s")


def cpu_name():
    import platform
    import subprocess
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def summarise(report):
    q = lambda xs: f"median {np.median(xs):.0f} (range {min(xs)} to {max(xs)})"  # noqa: E731
    for source in report["sources"]:
        rows = [r for r in report["start_nodes"] if r["source"] == source]
        print(f"{source}: one grid distinct useful {q([r['one_grid']['distinct_useful'] for r in rows])}, "
              f"node of {ds.EXAMPLES} {q([r['node']['distinct_useful'] for r in rows])}; "
              f"no-op actions {q([r['node']['no_op'] for r in rows])}; "
              f"seconds per grid naive {np.median([r['naive_seconds'] for r in rows]):.3f}, "
              f"cached {np.median([r['cached_seconds'] for r in rows]):.4f}")
        for depth in sorted({r["depth"] for r in report["generator"]}):
            gen = [r for r in report["generator"] if r["source"] == source and r["depth"] == depth]
            accepted = [r for r in gen if r["status"] == "accepted"]
            path = [c for r in accepted for c in r["path_useful_children"]]
            print(f"  depth {depth}: {len(accepted)}/{len(gen)} pass necessity "
                  f"({sum(r['status'] == 'unbuilt' for r in gen)} unbuilt); path children "
                  + (q(path) if path else "-"))
        cert = [r for r in report["certified"] if r["source"] == source]
        print(f"  shortest-program check at depth 4: {[r['status'] for r in cert]}, seconds "
              f"{[round(r['seconds']) for r in cert]}, joint states {[r.get('joint_states_by_depth') for r in cert]}")


if __name__ == "__main__":
    main()
