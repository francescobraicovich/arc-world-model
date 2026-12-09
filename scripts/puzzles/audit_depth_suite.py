#!/usr/bin/env python3
"""Audit a depth suite (data/depth_suite_<split>.json) without the generator's code.

    python scripts/puzzles/audit_depth_suite.py data/depth_suite_val.json --workers 24 --certify-fraction 0.25 \
        --training-data data/v2_full.pt --out runs/search_v2/audit_val.json

Every puzzle, with dreamer's own interpreter path (`search.interpreter.load_dsl` on padded grids; the generator used
arc3's `Interpreter` on unpadded ones) and dreamer's own checks (`search.puzzles`):
  replay        the hidden program maps the three example inputs and the test input to the stored outputs;
  length        the program has `depth` actions;
  necessity     deleting any one step stops it reproducing the examples (`puzzles.every_step_needed`);
  within two    no program of one or two actions reproduces the examples (`puzzles.shortest_within_two`, exhaustive);
  grids         four distinct start grids, none one colour, every grid within 10 x 10 and of the start's shape;
  source        the task belongs to the split (re-ARC tasks file, held-out training tasks, evaluation set) and real grids
                are grids of that task.
On a seeded `--certify-fraction` of the puzzles, the claim that no program of three actions or fewer exists is rechecked by
an implementation written here (`within_three`), and the joint-state counts are compared with the stored ones. With
`--training-data`, start grids and (start, output) pairs are looked up among the training split's grids.
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.dreamer.search import depth_suite as ds  # noqa: E402

_state = {}


def setup(arc_dir):
    from src.dreamer.search.interpreter import load_dsl
    torch.set_num_threads(1)
    _state["run"], _ = load_dsl(str(ds.arc3_path()))
    ds.arc3_path()
    from buffer import data_v2
    from buffer.interpreter import Interpreter
    _state["interp"] = Interpreter("default")
    cfg = data_v2.load_config()
    _state["rearc"] = data_v2.load_rearc_tasks(cfg)["tasks"]
    real = {}
    for which in ("training", "evaluation"):
        for task, grids in data_v2.load_real_grids(pathlib.Path(arc_dir), which, 10).items():
            real[(which, task)] = {ds.key_of([g]) for g in grids}
    _state["real"] = real


def padded(grid):
    from src.dreamer.search.interpreter import pad10
    return pad10(np.asarray(grid, dtype=np.int64))


def as_padded_puzzle(p):
    return {"inputs": torch.stack([padded(g) for g in p["inputs"]]), "outputs": torch.stack([padded(g) for g in p["outputs"]]),
            "test_input": padded(p["test_input"]), "test_output": padded(p["test_output"]), "program": list(p["program"])}


def within_three(interp, inputs, outputs):
    """Is there a program of three actions or fewer for these pairs? Written independently of depth_suite: the first
    two levels enumerate joint states; the third enumerates, for every distinct first-example grid at depth two, the
    actions that reach the first output, and only then the other examples. Returns (answer, joint states at 1 and 2)."""
    def key(grids):
        return b"".join(np.asarray(g.shape, np.int8).tobytes() + np.ascontiguousarray(g, np.int8).tobytes() + b";"
                        for g in grids)
    goal = key(outputs)
    level, seen, sizes = [tuple(inputs)], {key(inputs)}, []
    for _ in range(2):
        nxt = []
        for state in level:
            results = [interp.apply_all(g) for g in state]
            for a in range(interp.num_actions):
                child = tuple(r[a] for r in results)
                if any(c is None for c in child):
                    continue
                k = key(child)
                if k == goal:
                    return True, sizes
                if k not in seen:
                    seen.add(k)
                    nxt.append(child)
        sizes.append(len(nxt))
        level = nxt
    by_first = {}
    for state in level:
        by_first.setdefault(key(state[:1]), []).append(state)
    want0 = outputs[0]
    for states in by_first.values():
        for a, out in enumerate(interp.apply_all(states[0][0])):
            if out is None or out.shape != want0.shape or not np.array_equal(out, want0):
                continue
            triple = interp.decode_index(a)
            for state in states:
                ok = True
                for g, want in zip(state[1:], outputs[1:]):
                    r = interp.apply(g, triple)
                    if r is None or r.shape != want.shape or not np.array_equal(r, want):
                        ok = False
                        break
                if ok:
                    return True, sizes
    return False, sizes


def audit(job):
    p, certify = job
    from src.dreamer.search.puzzles import every_step_needed, run_program, shortest_within_two
    run = _state["run"]
    began = time.perf_counter()
    q = as_padded_puzzle(p)
    replay = all((out := run_program(run, q["program"], g)) is not None and torch.equal(out, w)
                 for g, w in zip(list(q["inputs"]) + [q["test_input"]], list(q["outputs"]) + [q["test_output"]]))
    grids = [np.asarray(g, dtype=np.int8) for g in p["inputs"] + [p["test_input"]]]
    outs = [np.asarray(g, dtype=np.int8) for g in p["outputs"] + [p["test_output"]]]
    starts_distinct = len({ds.key_of([g]) for g in grids}) == len(grids)
    no_one_colour = not any(ds.one_colour(g) for g in grids + outs)
    shapes = all(g.shape == o.shape and max(g.shape) <= 10 for g, o in zip(grids, outs))
    source_ok = True
    if p["source"] == "rearc":
        source_ok = p["task"] in _state["rearc"][p["split"]]
    elif p["source"] in ("arc_train", "arc_eval"):
        which = "training" if p["source"] == "arc_train" else "evaluation"
        task_grids = _state["real"].get((which, p["task"]), set())
        source_ok = all(ds.key_of([g]) in task_grids for g in grids)
        if p["source"] == "arc_train":
            source_ok = source_ok and p["task"] in _state["rearc"][p["split"]]
    row = {"id": p["id"], "source": p["source"], "depth": p["depth"], "replay": bool(replay),
           "length": len(p["program"]) == p["depth"], "necessity": bool(every_step_needed(q, run)),
           "within_two": int(shortest_within_two(q, run)), "starts_distinct": starts_distinct,
           "no_one_colour": no_one_colour, "shapes": shapes, "source_ok": bool(source_ok),
           "path_useful_children": p.get("path_useful_children"), "joint_states_by_depth": p.get("joint_states_by_depth")}
    if certify:
        found, sizes = within_three(_state["interp"], [np.asarray(g, np.int8) for g in p["inputs"]],
                                    [np.asarray(g, np.int8) for g in p["outputs"]])
        row["within_three"] = bool(found)
        row["joint_states_recounted"] = sizes
        row["joint_states_agree"] = sizes == p.get("joint_states_by_depth")
    row["seconds"] = time.perf_counter() - began
    return row


def training_overlap(puzzles, path):
    data = torch.load(path, weights_only=True)
    train = data["split"] == 0
    def unpad(g):
        g = g.numpy()
        rows, cols = int((g[:, 0] >= 0).sum()), int((g[0] >= 0).sum())
        return g[:rows, :cols]
    starts = {ds.key_of([unpad(g)]) for g in torch.unique(data["state"][train], dim=0)}
    pairs = {ds.key_of([unpad(s), unpad(t)]) for s, t in
             torch.unique(torch.stack([data["state"][train], data["target_state"][train]], 1), dim=0)}
    out = {"training_start_grids": len(starts), "training_pairs": len(pairs), "by_source": {}}
    for p in puzzles:
        grids = [np.asarray(g, np.int8) for g in p["inputs"] + [p["test_input"]]]
        targets = [np.asarray(g, np.int8) for g in p["outputs"] + [p["test_output"]]]
        cell = out["by_source"].setdefault(p["source"], {"grids": 0, "grids_in_training": 0, "pairs_in_training": 0})
        cell["grids"] += len(grids)
        cell["grids_in_training"] += sum(ds.key_of([g]) in starts for g in grids)
        cell["pairs_in_training"] += sum(ds.key_of([g, t]) in pairs for g, t in zip(grids, targets))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--certify-fraction", type=float, default=0.25)
    parser.add_argument("--arc-dir", default="data/arc1")
    parser.add_argument("--training-data", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    suite = json.loads(pathlib.Path(args.suite).read_text())
    puzzles = suite["puzzles"]
    rng = np.random.default_rng(20261117)
    certify = rng.random(len(puzzles)) < args.certify_fraction
    began = time.time()
    with mp.Pool(args.workers, initializer=setup, initargs=(args.arc_dir,)) as pool:
        rows = pool.map(audit, list(zip(puzzles, certify.tolist())), chunksize=1)
    report = {"suite": args.suite, "meta": suite["meta"], "cpu": cpu_name(), "certify_fraction": args.certify_fraction,
              "rows": rows, "seconds": time.time() - began}
    checks = ("replay", "length", "necessity", "starts_distinct", "no_one_colour", "shapes", "source_ok")
    report["failures"] = {c: [r["id"] for r in rows if not r[c]] for c in checks}
    report["failures"]["within_two"] = [r["id"] for r in rows if r["within_two"] != 0]
    report["failures"]["within_three"] = [r["id"] for r in rows if r.get("within_three")]
    report["failures"]["joint_states_disagree"] = [r["id"] for r in rows if "within_three" in r and not r["joint_states_agree"]]
    report["certified_checked"] = int(sum("within_three" in r for r in rows))
    counts = {}
    for r in rows:
        counts.setdefault(str(r["depth"]), {}).setdefault(r["source"], 0)
        counts[str(r["depth"])][r["source"]] += 1
    report["counts"] = counts
    if args.training_data:
        report["training_overlap"] = training_overlap(puzzles, args.training_data)
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in report["failures"].items()}))
    print("certified rechecked:", report["certified_checked"], "counts:", json.dumps(counts))
    if "training_overlap" in report:
        print(json.dumps(report["training_overlap"]["by_source"]))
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


if __name__ == "__main__":
    main()
