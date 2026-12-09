"""
How many re-ARC generators give grids that fit the 10 x 10 canvas, and how often?

For every task, draw `--calls` pairs at each difficulty ceiling in `--ub`, and record per task and ceiling: failures
(exception, timeout), seconds per call, the fraction of input grids and of output grids that fit the canvas (they count
separately, since each is a start grid), the number of distinct fitting grids, and how many of those are one colour.

    python rearc_gate.py --calls 40 --ub 0.25 0.5 1.0 --workers 8 --out docs/rearc_gate

Writes <out>.json (one record per task and ceiling) and <out>.md (the summary).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from rearc.sample import DrawFailed, call_ceiling, draw_pair, task_ids

MAX_SIDE = 10


def fits(grid: np.ndarray) -> bool:
    return max(grid.shape) <= MAX_SIDE


def measure(job):
    task_id, ub, calls, seed, timeout = job
    mixed = isinstance(ub, tuple)          # (low, high): each call draws its own ceiling, as the generator does
    record = {"task": task_id, "diff_ub": list(ub) if mixed else ub, "calls": calls, "failures": {}, "seconds": 0.0,
              "input_fits": 0, "output_fits": 0, "both_fit": 0, "distinct_fitting": 0, "one_colour_fitting": 0,
              "max_side": []}
    seen = set()
    for index in range(calls):
        began = time.perf_counter()
        try:
            key = f"gate:{seed}:{index}"
            ceiling = call_ceiling(key, *ub) if mixed else ub
            grid_in, grid_out = draw_pair(task_id, key, 0.0, ceiling, timeout)
        except DrawFailed as failure:
            record["failures"][failure.reason] = record["failures"].get(failure.reason, 0) + 1
            record["seconds"] += time.perf_counter() - began
            continue
        record["seconds"] += time.perf_counter() - began
        record["max_side"].append(int(max(grid_in.shape + grid_out.shape)))
        record["input_fits"] += fits(grid_in)
        record["output_fits"] += fits(grid_out)
        record["both_fit"] += fits(grid_in) and fits(grid_out)
        for grid in (grid_in, grid_out):
            if fits(grid):
                key = (grid.shape, grid.tobytes())
                if key not in seen:
                    seen.add(key)
                    record["distinct_fitting"] += 1
                    record["one_colour_fitting"] += int(np.unique(grid).size == 1)
    record["seconds_per_call"] = record.pop("seconds") / calls
    record["max_side"] = sorted(record["max_side"])[len(record["max_side"]) // 2] if record["max_side"] else None
    return record


def label(ub) -> str:
    return f"{ub[0]:g}-{ub[1]:g} (drawn per call)" if isinstance(ub, tuple) else f"{ub:g}"


def usable_tasks(records, calls, max_failure, min_fit_rate, min_distinct):
    """Task id -> reason for exclusion, or None when the task is usable. Judged on the records of the production setting."""
    verdict = {}
    for r in records:
        failures = sum(r["failures"].values()) / calls
        fit_rate = (r["input_fits"] + r["output_fits"]) / (2 * calls)
        if failures >= max_failure:
            verdict[r["task"]] = "fails"
        elif fit_rate < min_fit_rate:
            verdict[r["task"]] = "grids too large"
        elif r["distinct_fitting"] < min_distinct:
            verdict[r["task"]] = "too few distinct grids"
        else:
            verdict[r["task"]] = None
    return verdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=int, default=40)
    parser.add_argument("--ub", type=float, nargs="*", default=[0.25, 0.5, 1.0], help="fixed difficulty ceilings to report")
    parser.add_argument("--mixed", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                        help="also measure the production setting: each call draws its ceiling from [LOW, HIGH]")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="only the first N tasks (quick check)")
    parser.add_argument("--out", type=Path, default=Path("docs/rearc_gate"))
    parser.add_argument("--tasks-out", type=Path, default=None,
                        help="with --mixed: write the usable tasks and their train/val/test assignment here")
    parser.add_argument("--split-fractions", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--max-failure", type=float, default=0.10)
    parser.add_argument("--min-fit-rate", type=float, default=0.05, help="fitting grids per grid drawn")
    parser.add_argument("--min-distinct", type=int, default=30, help="distinct fitting grids among the calls")
    args = parser.parse_args()

    ids = task_ids()[: args.limit]
    settings = list(args.ub) + ([tuple(args.mixed)] if args.mixed else [])
    jobs = [(task_id, ub, args.calls, args.seed, args.timeout) for ub in settings for task_id in ids]
    print(f"{len(ids)} tasks x {len(settings)} settings x {args.calls} calls", flush=True)
    began = time.perf_counter()
    with Pool(args.workers) as pool:
        records = []
        for record in pool.imap(measure, jobs, chunksize=1):
            records.append(record)
            if len(records) % 200 == 0:
                print(f"{len(records)}/{len(jobs)} {time.perf_counter() - began:.0f}s", flush=True)
    key = lambda r: (str(r["diff_ub"]), r["task"])
    records.sort(key=key)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(
        {"calls_per_task": args.calls, "seed": args.seed, "timeout_seconds": args.timeout, "max_side": MAX_SIDE,
         "records": records}, indent=1))

    lines = ["# re-ARC generators against the 10 x 10 canvas", "",
             f"{len(ids)} generators, {args.calls} calls each per setting (difficulty drawn from [0, ceiling]), "
             f"seed {args.seed}, {args.timeout:g} s limit per call. A grid fits when its longer side is at most {MAX_SIDE}.", "",
             "| ceiling | tasks with a fitting grid | tasks where >= 25% of calls give a fitting input and output | "
             "tasks that fail on >= 10% of calls | mean seconds per call | mean fitting-grid rate (input / output) |",
             "|---|---|---|---|---|---|"]
    for ub in settings:
        rows = [r for r in records if r["diff_ub"] == (list(ub) if isinstance(ub, tuple) else ub)]
        any_fit = sum(r["input_fits"] + r["output_fits"] > 0 for r in rows)
        good = sum(r["both_fit"] >= 0.25 * args.calls for r in rows)
        failing = sum(sum(r["failures"].values()) >= 0.1 * args.calls for r in rows)
        seconds = np.mean([r["seconds_per_call"] for r in rows])
        lines.append(f"| {label(ub)} | {any_fit} | {good} | {failing} | {seconds:.4f} | "
                     f"{np.mean([r['input_fits'] for r in rows]) / args.calls:.2f} / "
                     f"{np.mean([r['output_fits'] for r in rows]) / args.calls:.2f} |")

    if args.mixed:
        rows = [r for r in records if r["diff_ub"] == list(args.mixed)]
        verdict = usable_tasks(rows, args.calls, args.max_failure, args.min_fit_rate, args.min_distinct)
        usable = sorted(t for t, v in verdict.items() if v is None)
        reasons = {why: sum(v == why for v in verdict.values()) for why in ("fails", "grids too large", "too few distinct grids")}
        fractions = np.asarray(args.split_fractions) / sum(args.split_fractions)
        order = list(usable)
        random.Random(args.split_seed).shuffle(order)
        cuts = np.round(np.cumsum(fractions) * len(order)).astype(int)
        split = {"train": sorted(order[: cuts[0]]), "val": sorted(order[cuts[0]: cuts[1]]), "test": sorted(order[cuts[1]:])}
        lines += ["", f"Production setting: ceiling drawn per call from [{args.mixed[0]:g}, {args.mixed[1]:g}]. "
                      f"A task is usable when it fails on under {args.max_failure:.0%} of calls, at least {args.min_fit_rate:.0%} "
                      f"of the grids it draws fit, and it gives at least {args.min_distinct} distinct fitting grids in {args.calls} calls.",
                  f"- usable: {len(usable)} of {len(verdict)}",
                  f"- excluded, failing: {reasons['fails']}; grids too large: {reasons['grids too large']}; "
                  f"too few distinct grids: {reasons['too few distinct grids']}",
                  f"- split of the usable tasks by a seeded shuffle (seed {args.split_seed}): "
                  + ", ".join(f"{name} {len(ids_)}" for name, ids_ in split.items())]
        if args.tasks_out:
            args.tasks_out.parent.mkdir(parents=True, exist_ok=True)
            args.tasks_out.write_text(json.dumps({
                "about": "re-ARC tasks usable under the 10 x 10 gate and their split. Written by rearc_gate.py; "
                         "the split is by task id and is never recomputed by the generator.",
                "difficulty_ceiling_range": args.mixed, "calls_per_task": args.calls, "gate_seed": args.seed,
                "criteria": {"max_failure_rate": args.max_failure, "min_fitting_grid_rate": args.min_fit_rate,
                             "min_distinct_fitting": args.min_distinct, "max_side": MAX_SIDE},
                "split_fractions": list(fractions), "split_seed": args.split_seed,
                "excluded": {t: v for t, v in sorted(verdict.items()) if v is not None},
                "tasks": split}, indent=1))
            lines.append(f"- written to {args.tasks_out}")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"{time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
