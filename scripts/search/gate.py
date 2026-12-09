#!/usr/bin/env python3
"""The gate before the tree runs (arc3 docs/project/plan.md 7.4), the closed-form control (decisions.md point 1), and the
per-node cost of the network arms. Calibration suite only.

    python scripts/search/gate.py data/depth_suite_val.json --run-dir runs/v2/reward_head_supervised_compositional_seed0 \
        --workers 16 --out runs/search_v2/gate.json

Nodes: for every puzzle, the start node and `--nodes-per-puzzle` - 1 further states of its hidden program (drawn by a
seed), so every node has a known next step. At each node the environment's full expansion gives every distinct useful
child and its true reward. For each arm the candidate set is the first K distinct useful children of its ordering:
  gradient   B, for every (restarts, steps) of the grid, objective the reward head;
  control    the same with the cross-entropy of the predicted next grid to the example outputs;
  scored     C, every action scored by the head, no gradient;
  floor      a random ordering.
Per node and arm: the expected overlap with the top five children by true reward (ties broken at random), its chance
value, whether the hidden program's next child is in the set, interpreter runs, and for gradient arms the number of
distinct actions the restarts' best snaps are and the distinct useful children they make.
Cost: on batches of 32 nodes of one puzzle (the tree's batch), GPU seconds per node for every arm and setting.
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.dreamer.search import depth_suite as ds  # noqa: E402
from src.dreamer.search import gate, tree  # noqa: E402
from src.dreamer.search import network_arms as na  # noqa: E402

SEED = 20261118


def path_states(interp, puzzle):
    states = [list(puzzle["inputs"])]
    for action in puzzle["program"]:
        states.append([interp.apply(g, interp.decode_index(int(action))) for g in states[-1]])
    return states


def settings_grid(args, objective):
    return [na.GradientSettings(r, s, args.learning_rate, objective)
            for r in (int(x) for x in args.restarts.split(",")) for s in (int(x) for x in args.steps.split(","))]


def name_of(arm, settings=None):
    return arm if settings is None else f"{arm}/r{settings.restarts}/s{settings.steps}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--nodes-per-puzzle", type=int, default=3)
    parser.add_argument("--restarts", default="4,8,16")
    parser.add_argument("--steps", default="5,10,20")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--timing-puzzles", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="first N puzzles only (a smoke test)")
    args = parser.parse_args()

    suite = json.loads(pathlib.Path(args.suite).read_text())
    raw = suite["puzzles"][:args.limit] if args.limit else suite["puzzles"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    began = time.time()
    scorer = na.load_search_model(args.run_dir, device)
    pool = tree.Pool(args.workers)
    interp = ds.interpreter()
    arms = ([("floor", None), ("scored", None)] + [("gradient", s) for s in settings_grid(args, "reward")]
            + [("control", s) for s in settings_grid(args, "cross_entropy")])
    rng = np.random.default_rng(SEED)
    rows = []
    for number, entry in enumerate(raw):
        puzzle = ds.as_arrays(entry)
        states = path_states(interp, puzzle)
        positions = [0] + sorted(rng.choice(np.arange(1, len(states) - 1), size=min(args.nodes_per_puzzle - 1,
                                                                                  len(states) - 2), replace=False).tolist())
        keys = [ds.key_of(states[i][:ds.EXAMPLES]) for i in positions]
        nexts = [ds.key_of(states[i + 1][:ds.EXAMPLES]) for i in positions]
        pool.set_outputs(puzzle["outputs"])
        scorer.set_outputs(puzzle["outputs"])
        full = pool.map_all(keys)
        children = [{k: v for _, k, v in kids} for kids, _ in full]
        grids = [tree.decode(k) for k in keys]
        seeds = [tree.node_seed(entry["seed"], k) for k in keys]
        per_node = [{"id": entry["id"], "source": entry["source"], "depth": entry["depth"], "position": int(p),
                     "children": len(c), "next_in_top5": gate.top_overlap(c, [n]) > 0, "next_reward": c.get(n),
                     "arms": {}} for p, c, n in zip(positions, children, nexts)]
        for arm, settings in arms:
            firsts = None
            if arm == "floor":
                orders = tree.random_order(entry["seed"], interp.num_actions)(keys, tree.Costs())
            elif arm == "scored":
                orders = [torch.argsort(-r, stable=True).numpy() for r in scorer.scored_rewards(grids)]
            else:
                orders, firsts = scorer.gradient_orders(grids, settings, seeds)
            chosen = pool.map_ordered([(k, np.asarray(o, dtype=np.int16), args.count) for k, o in zip(keys, orders)])
            snapped = None
            if firsts is not None:
                snapped = pool.map_ordered([(k, np.asarray(list(dict.fromkeys(f)), dtype=np.int16), len(f))
                                            for k, f in zip(keys, firsts)])
            for i, (kids, runs) in enumerate(chosen):
                got = [k for _, k, _ in kids]
                cell = {"overlap": gate.top_overlap(children[i], got), "chance": gate.chance_overlap(len(children[i]), args.count),
                        "candidates": len(got), "next_found": nexts[i] in set(got), "runs": runs}
                if firsts is not None:
                    cell["distinct_first_actions"] = len(set(firsts[i]))
                    cell["distinct_first_children"] = len(snapped[i][0])
                per_node[i]["arms"][name_of(arm, settings)] = cell
        rows += per_node
        if (number + 1) % 10 == 0:
            print(f"{number + 1}/{len(raw)} puzzles, {time.time() - began:.0f}s", flush=True)

    timing = time_arms(args, raw, scorer, pool, interp, arms)
    report = {"suite": args.suite, "run_dir": args.run_dir, "count": args.count, "top": gate.TOP,
              "hardware": tree.hardware(), "rows": rows, "timing": timing, "seconds": time.time() - began}
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report))
    summarise(report)
    print(f"wrote {path} in {report['seconds']:.0f}s")
    pool.close()


def time_arms(args, raw, scorer, pool, interp, arms):
    """GPU seconds per node on batches of 32 children of a puzzle's start node (the tree's batch size)."""
    out = []
    picked = [p for p in raw if p["depth"] == max(q["depth"] for q in raw)][:args.timing_puzzles]
    for entry in picked:
        puzzle = ds.as_arrays(entry)
        pool.set_outputs(puzzle["outputs"])
        scorer.set_outputs(puzzle["outputs"])
        kids, _ = pool.map_all([ds.key_of(puzzle["inputs"])])[0]
        keys = [k for _, k, _ in sorted(kids, key=lambda c: -c[2])][:tree.BATCH]
        grids = [tree.decode(k) for k in keys]
        seeds = [tree.node_seed(entry["seed"], k) for k in keys]
        began = time.perf_counter()
        pool.map_all(keys)
        environment = (time.perf_counter() - began) / len(keys)
        for arm, settings in arms:
            if arm == "floor":
                continue
            for repeat in range(2):                     # the first call warms the kernels up
                na.synchronise(scorer.device)
                began = time.perf_counter()
                if arm == "scored":
                    scorer.scored_rewards(grids)
                else:
                    scorer.gradient_orders(grids, settings, seeds)
                na.synchronise(scorer.device)
                seconds = time.perf_counter() - began
            out.append({"id": entry["id"], "arm": name_of(arm, settings), "nodes": len(keys),
                        "seconds_per_node": seconds / len(keys), "environment_seconds_per_node": environment,
                        "workers": args.workers})
    return out


def summarise(report):
    rows = report["rows"]
    names = list(rows[0]["arms"])
    print(f"{len(rows)} nodes; children median {np.median([r['children'] for r in rows]):.0f}")
    timing = {}
    for t in report["timing"]:
        timing.setdefault(t["arm"], []).append(t["seconds_per_node"])
    for name in names:
        cells = [r["arms"][name] for r in rows]
        recall = np.mean([c["overlap"] / max(1, gate.top_size(r["children"])) for c, r in zip(cells, rows)])
        chance = np.mean([c["chance"] / max(1, gate.top_size(r["children"])) for c, r in zip(cells, rows)])
        line = (f"{name:22s} top-5 recall {recall:.3f} (chance {chance:.3f}); next step found "
                f"{np.mean([c['next_found'] for c in cells]):.3f}; runs {np.median([c['runs'] for c in cells]):.0f}")
        if "distinct_first_actions" in cells[0]:
            line += (f"; distinct snapped actions {np.median([c['distinct_first_actions'] for c in cells]):.0f}, "
                     f"children {np.median([c['distinct_first_children'] for c in cells]):.0f}")
        if name in timing:
            line += f"; GPU s/node {np.median(timing[name]):.4f}"
        print(line)


if __name__ == "__main__":
    main()
