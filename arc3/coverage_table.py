"""
Which official ARC-1 training tasks does the action space express, and with how many actions?

For every task whose grids all fit the 10 x 10 canvas, run an exact search with the
real DSL: depth 1 (every action), then depth 2 (every action after every distinct
result of every action), and report the first program that maps every train input
and the test input to its output. Nothing deeper is searched (depth 3 is about 27
million runs per task). The DSL never changes a grid's shape, so tasks whose output
shape differs from the input shape cannot be solved and are reported as such.

    python coverage_table.py --arc-dir <folder with arc-agi_training_challenges.json> --out docs/coverage_table

Writes <out>.json (one record per task) and <out>.md (the table).
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from action_space import ARCActionSpace

MAX_SIDE = 10
_SPACE = None


def _space():
    global _SPACE
    if _SPACE is None:
        _SPACE = ARCActionSpace(preset="default", mode="factorized")
    return _SPACE


def load_tasks(arc_dir: Path):
    challenges = json.load((arc_dir / "arc-agi_training_challenges.json").open())
    solutions = json.load((arc_dir / "arc-agi_training_solutions.json").open())
    tasks = {}
    for task_id, task in challenges.items():
        pairs = [(np.array(p["input"], dtype=np.int8), np.array(p["output"], dtype=np.int8)) for p in task["train"]]
        pairs += [(np.array(t["input"], dtype=np.int8), np.array(s, dtype=np.int8))
                  for t, s in zip(task["test"], solutions[task_id])]
        tasks[task_id] = pairs
    return tasks


def fits(pairs) -> bool:
    return all(max(grid.shape) <= MAX_SIDE for pair in pairs for grid in pair)


def expand(grid: np.ndarray):
    """Yield (action, result) for every action; result is None when the DSL raises."""
    space = _space()
    for c, colour_fn in enumerate(space._lib_c):
        try:
            colour = colour_fn(grid)
        except Exception:
            colour = None
        for s, select_fn in enumerate(space._lib_s):
            try:
                mask = None if colour is None else select_fn(grid, colour)
            except Exception:
                mask = None
            for t, transform_fn in enumerate(space._lib_t):
                if mask is None:
                    yield (c, s, t), None
                    continue
                try:
                    yield (c, s, t), np.asarray(transform_fn(grid, mask))
                except Exception:
                    yield (c, s, t), None


def run_program(program, grid):
    space = _space()
    for c, s, t in program:
        try:
            colour = space._lib_c[c](grid)
            grid = np.asarray(space._lib_t[t](grid, space._lib_s[s](grid, colour)))
        except Exception:
            return None
    return grid


def same(a, b) -> bool:
    return a is not None and a.shape == b.shape and bool(np.array_equal(a, b))


def solves_all(program, pairs) -> bool:
    return all(same(run_program(program, grid), target) for grid, target in pairs)


def search_task(item):
    task_id, pairs = item
    began = time.perf_counter()
    first_in, first_out = pairs[0]
    record = {"task": task_id, "pairs": len(pairs),
              "same_shape": all(i.shape == o.shape for i, o in pairs),
              "program": None, "depth": None}
    if not record["same_shape"]:
        record["seconds"] = 0.0
        return record

    children = {}                                    # distinct results of one action: key -> (action, grid)
    for action, result in expand(first_in):
        if result is None:
            continue
        if same(result, first_out) and solves_all([action], pairs):
            record.update(program=[action], depth=1, seconds=time.perf_counter() - began)
            return record
        if result.shape == first_in.shape and np.array_equal(result, first_in):
            continue                                 # a no-op never starts a shorter program
        children.setdefault((result.shape, result.tobytes()), (action, result))
    record["distinct_children"] = len(children)

    for action, child in children.values():
        for second, result in expand(child):
            if same(result, first_out) and solves_all([action, second], pairs):
                record.update(program=[action, second], depth=2, seconds=time.perf_counter() - began)
                return record
    record["seconds"] = time.perf_counter() - began
    return record


def describe(program):
    space = _space()
    return " ; ".join(space.action_to_str({"colour": c, "selection": s, "transform": t}) for c, s, t in program)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arc-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("docs/coverage_table"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="only the first N tasks (for a quick check)")
    args = parser.parse_args()

    tasks = load_tasks(args.arc_dir)
    small = {k: v for k, v in tasks.items() if fits(v)}
    items = list(small.items())[: args.limit]
    print(f"{len(tasks)} training tasks, {len(small)} fit {MAX_SIDE} x {MAX_SIDE}; searching {len(items)}", flush=True)

    began = time.perf_counter()
    records = []
    with Pool(args.workers) as pool:
        for record in pool.imap_unordered(search_task, items):
            records.append(record)
            print(f"{len(records):3d}/{len(items)} {record['task']} depth={record['depth']} "
                  f"same_shape={record['same_shape']} {record.get('seconds', 0):.0f}s", flush=True)
    records.sort(key=lambda r: r["task"])
    for record in records:
        record["description"] = describe(record["program"]) if record["program"] else None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(records, indent=1))
    by_depth = {d: sum(r["depth"] == d for r in records) for d in (1, 2)}
    shape = sum(not r["same_shape"] for r in records)
    lines = [
        "# Coverage of the ARC-1 training tasks by the action space",
        "",
        f"Tasks whose every grid fits {MAX_SIDE} x {MAX_SIDE}: {len(small)} of {len(tasks)}; searched: {len(records)}.",
        f"Exact search with the real DSL, depth 1 then depth 2, over all {np.prod(list(_space().sizes.values()))} actions, "
        "against every train pair and the test pair. Deeper programs were not searched.",
        "",
        f"- solved by one action: {by_depth[1]}",
        f"- solved by two actions: {by_depth[2]}",
        f"- output shape differs from input shape (the DSL never changes a grid's shape): {shape}",
        f"- not solved within two actions: {len(records) - by_depth[1] - by_depth[2] - shape}",
        f"- search time: {time.perf_counter() - began:.0f} s on {args.workers} workers",
        "",
        "| task | pairs | same shape | shortest program found | program |",
        "|---|---|---|---|---|",
    ]
    for r in records:
        shortest = r["depth"] if r["depth"] else ("not expressible (shape)" if not r["same_shape"] else "> 2")
        lines.append(f"| {r['task']} | {r['pairs']} | {'yes' if r['same_shape'] else 'no'} | {shortest} | {r['description'] or ''} |")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
