#!/usr/bin/env python3
"""Tables for the question-B results files (arc3 docs/project/results/), regenerated from the raw JSON files.

    python scripts/report/report_search_v2.py suite        # branching, generator counts, audit (results/depth_suite.md)
    python scripts/report/report_search_v2.py calibration  # arm A on the calibration suite (results/environment_calibration.md)
    python scripts/report/report_search_v2.py gate         # the gate and the control (results/gate.md)
    python scripts/report/report_search_v2.py benchmark    # A's node throughput per CPU type
    python scripts/report/report_search_v2.py step9 --suite test   # B against A, C and the floor by depth (results/question_b.md)

Every number in those files is printed here; nothing is copied by hand.
"""
import argparse
from collections import Counter
import glob
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

RUNS = pathlib.Path("runs/search_v2")
SOURCES = ("random", "rearc", "arc_train", "arc_eval")


def med(values, digits=0):
    values = list(values)
    if not values:
        return "-"
    fmt = f"{{:.{digits}f}}"
    return f"{fmt.format(np.median(values))} ({fmt.format(min(values))} to {fmt.format(max(values))})"


def load_jsonl(pattern):
    rows = []
    for path in sorted(glob.glob(str(pattern))):
        rows += [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]
    return rows


# ───────────────────────────────── suite ───────────────────────────────── #
def suite(args):
    b = json.loads((RUNS / "branching_laptop.json").read_text())
    print(f"## Branching (validation sources, {b['cpu']}, one core)\n")
    print("| source | start nodes | distinct useful children, one grid | node of three grids | no-op actions (node) | "
          "one-colour actions (node) | s per full expansion of one grid, naive / cached |")
    print("|---|---|---|---|---|---|---|")
    for s in b["sources"]:
        rows = [r for r in b["start_nodes"] if r["source"] == s]
        print(f"| {s} | {len(rows)} | {med(r['one_grid']['distinct_useful'] for r in rows)} | "
              f"{med(r['node']['distinct_useful'] for r in rows)} | {med(r['node']['no_op'] for r in rows)} | "
              f"{med(r['node']['one_colour'] for r in rows)} | {np.median([r['naive_seconds'] for r in rows]):.3f} / "
              f"{np.median([r['cached_seconds'] for r in rows]):.4f} |")
    print("\nSpeed-up of the cached expansion: " + "; ".join(
        f"{s}: ratio of medians {np.median([r['naive_seconds'] for r in b['start_nodes'] if r['source'] == s]) / np.median([r['cached_seconds'] for r in b['start_nodes'] if r['source'] == s]):.1f}, "
        f"median ratio {np.median([r['naive_seconds'] / r['cached_seconds'] for r in b['start_nodes'] if r['source'] == s]):.1f}"
        for s in b["sources"]))
    print("\n## Generator pilot (no shortest-program check): candidates passing necessity, of "
          f"{b['arguments']['candidates']} per cell\n")
    depths = sorted({r["depth"] for r in b["generator"]})
    print("| source | " + " | ".join(str(d) for d in depths) + " |")
    print("|---|" + "---|" * len(depths))
    for s in b["sources"]:
        cells = []
        for d in depths:
            g = [r for r in b["generator"] if r["source"] == s and r["depth"] == d]
            cells.append(str(sum(r["status"] == "accepted" for r in g)))
        print(f"| {s} | " + " | ".join(cells) + " |")
    for split in ("val", "test"):
        path = pathlib.Path(f"data/depth_suite_{split}.json")
        if not path.exists():
            print(f"\n({path} not built)")
            continue
        data = json.loads(path.read_text())
        meta, puzzles = data["meta"], data["puzzles"]
        print(f"\n## Suite `{split}`: {len(puzzles)} puzzles, {meta['per_set']} per set and depth\n")
        print("| depth | source | candidates | rejected: necessity | rejected: program of <= 3 found (by length) | "
              "accepted | CPU s |")
        print("|---|---|---|---|---|---|---|")
        for st in meta["strata"]:
            c = st["counts"]
            lengths = ", ".join(f"{k}: {v}" for k, v in sorted(st["shortest_found"].items()))
            print(f"| {st['depth']} | {st['source']} | {st['candidates']} | {c['necessity']} | {c['shortest']} ({lengths}) | "
                  f"{c['accepted']} | {st['cpu_seconds']:.0f} |")
        print("\n| source | candidates | rejected: necessity | rejected: program of <= 3 found | accepted | "
              "accepted per candidate passing necessity | CPU hours |")
        print("|---|---|---|---|---|---|---|")
        for s in meta["sources"]:
            sts = [st for st in meta["strata"] if st["source"] == s]
            total = {k: sum(st["counts"][k] for st in sts) for k in ("necessity", "shortest", "accepted")}
            candidates = sum(st["candidates"] for st in sts)
            print(f"| {s} | {candidates} | {total['necessity']} | {total['shortest']} | {total['accepted']} | "
                  f"{total['accepted'] / (candidates - total['necessity'] - sum(st['counts'].get('unbuilt', 0) for st in sts)):.2f} | "
                  f"{sum(st['cpu_seconds'] for st in sts) / 3600:.1f} |")
        print("\n| source | joint states at depth 1 | at depth 2 | distinct useful children along hidden paths |")
        print("|---|---|---|---|")
        for s in meta["sources"]:
            ps = [p for p in puzzles if p["source"] == s]
            print(f"| {s} | {med(p['joint_states_by_depth'][0] for p in ps)} | {med(p['joint_states_by_depth'][1] for p in ps)} | "
                  f"{med(c for p in ps for c in p['path_useful_children'])} |")
        audit = RUNS / f"audit_{split}.json"
        if audit.exists():
            a = json.loads(audit.read_text())
            print(f"\nAudit ({a['cpu']}): " + ", ".join(f"{k} failures {len(v)}" for k, v in a["failures"].items())
                  + f"; no-program-of-three rechecked on {a['certified_checked']} puzzles.")
            if "training_overlap" in a:
                o = a["training_overlap"]
                print("Training overlap: " + "; ".join(
                    f"{s}: {c['grids_in_training']} of {c['grids']} puzzle grids appear as the current grid of a training row, "
                    f"{c['pairs_in_training']} (grid, output) pairs as a (current grid, target) pair"
                    for s, c in o["by_source"].items()))
        laptop = RUNS / f"audit_{split}_laptop.json"
        if laptop.exists():
            a = json.loads(laptop.read_text())
            print(f"\nReplay on {a['cpu']}: " + ", ".join(f"{k} failures {len(v)}" for k, v in a["failures"].items()))


# ─────────────────────────────── benchmark ─────────────────────────────── #
def benchmark(args):
    for path in sorted((RUNS / "benchmark").glob("environment_*.json")):
        b = json.loads(path.read_text())
        print(f"\n{b['hardware'].get('cpu')} ({b['hardware']['host']}, {b['hardware']['cores_visible']} cores)")
        for workers in sorted({r["workers"] for r in b["runs"]}):
            rows = [r for r in b["runs"] if r["workers"] == workers]
            print(f"  workers {workers:3d}: nodes per second {med((r['nodes_per_second'] for r in rows), 1)}, "
                  f"children per node {med(r['children'] / r['nodes_expanded'] for r in rows)}")


# ────────────────────────────── calibration ────────────────────────────── #
def time_to_solve(row):
    return row["at_found"]["seconds"] if row["solved"] else float("inf")


def success_at(rows, budget, key="seconds"):
    return float(np.mean([(r["solved"] and r["at_found"][key] <= budget) for r in rows]))


def calibration(args):
    rows = load_jsonl(RUNS / args.suite / f"{args.arm}.*.jsonl")
    if not rows:
        print("no rows")
        return
    meta = rows[0]["meta"]
    print(f"{args.arm} on `{args.suite}`: {len(rows)} puzzles, cap {meta['seconds_cap']} s, batch {meta['batch']}, "
          f"{meta['hardware'].get('cpu')} x {meta['workers']} workers")
    budgets = [0.1, 0.3, 1, 3, 10, 30, 60, 120, 300]
    budgets = [b for b in budgets if b <= meta["seconds_cap"]]
    print("\n| depth | puzzles | " + " | ".join(f"solved by {b} s" for b in budgets) + " | found (any test) | median s to solve |")
    print("|---|---|" + "---|" * (len(budgets) + 2))
    for d in sorted({r["depth"] for r in rows}):
        rs = [r for r in rows if r["depth"] == d]
        times = sorted(time_to_solve(r) for r in rs)
        median = times[len(times) // 2] if len(times) % 2 else (times[len(times) // 2 - 1] + times[len(times) // 2]) / 2
        cell = "> cap" if not np.isfinite(median) else f"{median:.2f}"
        print(f"| {d} | {len(rs)} | " + " | ".join(f"{success_at(rs, b):.2f}" for b in budgets)
              + f" | {np.mean([r['found'] for r in rs]):.2f} | {cell} |")
    print("\n| depth | nodes expanded at the end (solved or cap) | interpreter runs | nodes per second | found length vs depth |")
    print("|---|---|---|---|---|")
    for d in sorted({r["depth"] for r in rows}):
        rs = [r for r in rows if r["depth"] == d]
        ends = [r["at_found"] or r["final"] for r in rs]
        lengths = [len(r["program"]) for r in rs if r["found"]]
        print(f"| {d} | {med(e['nodes_expanded'] for e in ends)} | {med(e['interpreter_runs'] for e in ends)} | "
              f"{med((e['nodes_expanded'] / e['seconds'] for e in ends if e['seconds'] > 0), 0)} | "
              f"{', '.join(f'{L}: {lengths.count(L)}' for L in sorted(set(lengths))) or '-'} |")
    print("\nBy source (solved by the cap): " + "; ".join(
        f"{s} {success_at([r for r in rows if r['source'] == s], meta['seconds_cap']):.2f}"
        for s in SOURCES if any(r["source"] == s for r in rows)))
    solved = [r for r in rows if r["solved"]]
    unfound = [r for r in rows if not r["found"]]
    print(f"\nSolved {len(solved)} of {len(rows)}; found {sum(r['found'] for r in rows)} "
          f"(of which the test output is wrong: {sum(r['found'] and not r['solved'] for r in rows)}). "
          f"Seconds to solve, solved puzzles: {med((r['at_found']['seconds'] for r in solved), 2)}"
          if solved else f"\nSolved 0 of {len(rows)}.")
    if unfound:
        print(f"Not found at the cap: {len(unfound)}; stopped by {dict(Counter(r['stopped'] for r in unfound))}; "
              f"deepest node expanded {med(r['max_depth_expanded'] for r in unfound)}; "
              f"open nodes left {med(r['frontier_left'] for r in unfound)}; joint states seen {med(r['states_seen'] for r in unfound)}")
    for other in ("environment", "floor"):
        if other == args.arm:
            continue
        theirs = {r["id"]: r for r in load_jsonl(RUNS / args.suite / f"{other}.*.jsonl")}
        if theirs:
            pairs = Counter((r["solved"], theirs[r["id"]]["solved"]) for r in rows if r["id"] in theirs)
            print(f"Against {other} on the same {sum(pairs.values())} puzzles: both solved {pairs[(True, True)]}, "
                  f"only {args.arm} {pairs[(True, False)]}, only {other} {pairs[(False, True)]}, "
                  f"neither {pairs[(False, False)]}")


# ────────────────────────────────── gate ────────────────────────────────── #
def gate_report(args):
    from src.dreamer.search import gate
    g = json.loads((RUNS / "gate.json").read_text())
    rows = g["rows"]
    names = list(rows[0]["arms"])
    timing = {}
    for t in g["timing"]:
        timing.setdefault(t["arm"], []).append(t["seconds_per_node"])
    env = np.median([t["environment_seconds_per_node"] for t in g["timing"]]) if g["timing"] else float("nan")
    print(f"{len(rows)} nodes from {len({r['id'] for r in rows})} calibration puzzles; K = {g['count']}; "
          f"{g['hardware'].get('gpu')}, {g['hardware'].get('cpu')}; distinct useful children per node {med(r['children'] for r in rows)}; "
          f"environment s/node with {g['timing'][0]['workers'] if g['timing'] else '?'} workers {env:.4f}\n")
    print("| arm | top-5 recall | chance (K random children) | next hidden step in set | interpreter runs per node | "
          "distinct snapped actions (of R) | distinct children of those | GPU s per node |")
    print("|---|---|---|---|---|---|---|---|")
    for name in names:
        cells = [r["arms"][name] for r in rows]
        recall = np.mean([c["overlap"] / max(1, gate.top_size(r["children"])) for c, r in zip(cells, rows)])
        chance = np.mean([c["chance"] / max(1, gate.top_size(r["children"])) for c, r in zip(cells, rows)])
        snapped = med(c["distinct_first_actions"] for c in cells) if "distinct_first_actions" in cells[0] else "-"
        kids = med(c["distinct_first_children"] for c in cells) if "distinct_first_children" in cells[0] else "-"
        gpu = f"{np.median(timing[name]):.4f}" if name in timing else "-"
        print(f"| {name} | {recall:.3f} | {chance:.3f} | {np.mean([c['next_found'] for c in cells]):.3f} | "
              f"{med(c['runs'] for c in cells)} | {snapped} | {kids} | {gpu} |")
    print("\nTop-5 recall by puzzle depth:\n")
    depths = sorted({r["depth"] for r in rows})
    print("| arm | " + " | ".join(str(d) for d in depths) + " |")
    print("|---|" + "---|" * len(depths))
    for name in names:
        cells = []
        for d in depths:
            rs = [r for r in rows if r["depth"] == d]
            cells.append(f"{np.mean([r['arms'][name]['overlap'] / max(1, gate.top_size(r['children'])) for r in rs]):.2f}")
        print(f"| {name} | " + " | ".join(cells) + " |")
    # Differences between arms at node level, with a bootstrap over puzzles (a puzzle's three nodes move together).
    ids = sorted({r["id"] for r in rows})
    by_puzzle = {i: [r for r in rows if r["id"] == i] for i in ids}
    rng = np.random.default_rng(0)
    draws = rng.integers(len(ids), size=(2000, len(ids)))

    def per_puzzle(name, metric):
        out = []
        for i in ids:
            rs = by_puzzle[i]
            if metric == "recall":
                out.append(np.mean([r["arms"][name]["overlap"] / max(1, gate.top_size(r["children"])) for r in rs]))
            else:
                out.append(np.mean([r["arms"][name]["next_found"] for r in rs]))
        return np.array(out)

    pairs = [("gradient/r16/s5", "floor"), ("gradient/r16/s20", "floor"), ("control/r16/s5", "gradient/r16/s5"),
             ("control/r16/s20", "gradient/r16/s20"), ("control/r16/s20", "floor"), ("scored", "floor")]
    print("\nDifferences at node level, 95% bootstrap over the 270 puzzles (nodes of a puzzle resampled together):\n")
    print("| comparison | top-5 recall | next hidden step in set |")
    print("|---|---|---|")
    for a, b in pairs:
        if a not in names or b not in names:
            continue
        cells = []
        for metric in ("recall", "next"):
            d = per_puzzle(a, metric) - per_puzzle(b, metric)
            boot = d[draws].mean(1)
            cells.append(f"{d.mean():+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]")
        print(f"| {a} minus {b} | " + " | ".join(cells) + " |")
    spread = RUNS / "latent_spread.json"
    if spread.exists():
        sp = json.loads(spread.read_text())
        print("\nAction latent (means of each row's Gaussian; the restarts start from N(0, I), whose draws have norm about "
              f"{sp['colour']['prior_draw_norm_expected']:.2f}): " + "; ".join(
                  f"{k}: {v['rows']} rows, mean norm {v['mean_norm']:.2f}, nearest-neighbour distance {v['nearest_neighbour_distance_median']:.2f}, "
                  f"median sigma {v['sigma_median']:.3f}" for k, v in sp.items()))
    # The settings rule of decisions.md: cheapest (R, S) whose recall is within 0.05 of the best.
    grads = [n for n in names if n.startswith("gradient/")]
    if grads and timing:
        recall = {n: np.mean([r["arms"][n]["overlap"] / max(1, gate.top_size(r["children"])) for r in rows]) for n in grads}
        best = max(recall.values())
        eligible = [n for n in grads if recall[n] >= best - 0.05 and n in timing]
        chosen = min(eligible, key=lambda n: np.median(timing[n]))
        print(f"\nSettings rule: best recall {best:.3f}; within 0.05: {', '.join(eligible)}; cheapest: **{chosen}**")


# ───────────────────────────────── step 9 ───────────────────────────────── #
ARM_ORDER = ("environment", "gradient", "scored", "floor", "control")
ARM_NAME = {"environment": "A (environment)", "gradient": "B (gradient)", "scored": "C (scored)", "floor": "floor",
            "control": "control (cross-entropy)"}


def step9(args):
    from src.dreamer.search import curves
    rows = {arm: load_jsonl(RUNS / args.suite / f"{arm}.*.jsonl") for arm in ARM_ORDER}
    rows = {arm: r for arm, r in rows.items() if r}
    if not rows:
        print("no rows")
        return
    cap = min(r[0]["meta"]["seconds_cap"] for r in rows.values())
    grid = curves.log_grid(0.05, cap, 20)
    depths = sorted({r["depth"] for rs in rows.values() for r in rs})
    summary = {"suite": args.suite, "cap": cap, "grid": grid, "arms": list(rows), "depths": depths, "strata": {},
               "hardware": {arm: rs[0]["meta"]["hardware"] for arm, rs in rows.items()},
               "workers": {arm: rs[0]["meta"]["workers"] for arm, rs in rows.items()}}
    for arm, rs in rows.items():
        print(f"{ARM_NAME[arm]}: {len(rs)} puzzles; {rs[0]['meta']['hardware'].get('cpu')} x {rs[0]['meta']['workers']} workers; "
              f"GPU {rs[0]['meta']['hardware'].get('gpu', 'none')}; settings {rs[0]['meta']['settings']}")
    fixed = [b for b in (1.0, 10.0, cap) if b <= cap]
    for d in depths:
        by_arm = {arm: [r for r in rs if r["depth"] == d] for arm, rs in rows.items()}
        stratum = {}
        for key, budgets in (("seconds", grid), ("runs", None), ("passes", None)):
            if budgets is None:
                finite = [curves.cost_to_solve(r, key) for rs in by_arm.values() for r in rs]
                finite = [v for v in finite if np.isfinite(v) and v > 0]
                if not finite:
                    continue
                budgets = curves.log_grid(max(1.0, min(finite)), max(finite), 20)
            stratum[key] = curves.bootstrap(by_arm, budgets, key, resamples=args.resamples)
        stratum["fixed"] = curves.bootstrap(by_arm, fixed, "seconds", resamples=args.resamples)
        ends = {arm: [r["at_found"] or r["final"] for r in rs] for arm, rs in by_arm.items()}
        stratum["tree"] = {arm: {"nodes_expanded_median": float(np.median([e["nodes_expanded"] for e in es])),
                                 "interpreter_runs_median": float(np.median([e["interpreter_runs"] for e in es])),
                                 "children_per_node_median": float(np.median([e["children"] / max(1, e["nodes_expanded"]) for e in es])),
                                 "runs_per_node_median": float(np.median([e["interpreter_runs"] / max(1, e["nodes_expanded"]) for e in es])),
                                 "nodes_per_second_median": float(np.median([e["nodes_expanded"] / e["seconds"] for e in es if e["seconds"] > 0])),
                                 "found": float(np.mean([r["found"] for r in by_arm[arm]])),
                                 "solved": float(np.mean([r["solved"] for r in by_arm[arm]]))}
                           for arm, es in ends.items()}
        summary["strata"][str(d)] = stratum
    out = RUNS / f"step9_{args.suite}.json"
    out.write_text(json.dumps(summary))
    # Tables.
    print("\nSuccess (solved) at fixed wall-clock budgets, 95% paired bootstrap over the puzzles of each depth:\n")
    print("| depth | puzzles | " + " | ".join(f"{ARM_NAME[a]} at {b:g} s" for b in fixed for a in rows) + " |")
    print("|---|---|" + "---|" * (len(fixed) * len(rows)))
    for d in depths:
        f = summary["strata"][str(d)]["fixed"]
        cells = []
        for j, _ in enumerate(fixed):
            for a in rows:
                c = f["arms"][a]
                cells.append(f"{c['success'][j]:.2f} [{c['success_lo'][j]:.2f}, {c['success_hi'][j]:.2f}]")
        print(f"| {d} | {f['puzzles']} | " + " | ".join(cells) + " |")
    print("\nDifference from A in success, same budgets:\n")
    others = [a for a in rows if a != "environment"]
    print("| depth | " + " | ".join(f"{ARM_NAME[a]} - A at {b:g} s" for b in fixed for a in others) + " |")
    print("|---|" + "---|" * (len(fixed) * len(others)))
    for d in depths:
        f = summary["strata"][str(d)]["fixed"]
        cells = []
        for j, _ in enumerate(fixed):
            for a in others:
                c = f["arms"][a]
                if "minus_reference" in c:
                    cells.append(f"{c['minus_reference'][j]:+.2f} [{c['minus_reference_lo'][j]:+.2f}, {c['minus_reference_hi'][j]:+.2f}]")
                else:
                    cells.append("-")
        print(f"| {d} | " + " | ".join(cells) + " |")
    print("\nWall-clock to 50% solved (median time to solve, unsolved = infinite; censored if under half solve within the cap):\n")
    print("| depth | " + " | ".join(ARM_NAME[a] for a in rows) + " |")
    print("|---|" + "---|" * len(rows))
    for d in depths:
        f = summary["strata"][str(d)]["seconds"]
        cells = []
        for a in rows:
            c = f["arms"][a]
            if c["median"] is None:
                cells.append(f"> {cap:g} s (censored)")
            elif c["median_lo"] is None:
                cells.append(f"{c['median']:.2f} s [interval censored in {c['median_censored_share']:.0%} of resamples]")
            else:
                cells.append(f"{c['median']:.2f} s [{c['median_lo']:.2f}, {c['median_hi']:.2f}]")
        print(f"| {d} | " + " | ".join(cells) + " |")
    print("\nTree size and cost per node (medians over puzzles, at the solve or at the cap):\n")
    print("| depth | arm | nodes expanded | interpreter runs | children per node | runs per node | nodes per second | found | solved |")
    print("|---|---|---|---|---|---|---|---|---|")
    for d in depths:
        for a in rows:
            t = summary["strata"][str(d)]["tree"][a]
            print(f"| {d} | {ARM_NAME[a]} | {t['nodes_expanded_median']:.0f} | {t['interpreter_runs_median']:.0f} | "
                  f"{t['children_per_node_median']:.1f} | {t['runs_per_node_median']:.0f} | {t['nodes_per_second_median']:.1f} | "
                  f"{t['found']:.2f} | {t['solved']:.2f} |")
    print(f"\nwrote {out}")


def pilot(args):
    """The GPU cost pilot (decisions.md, "A cost pilot"): per arm, success and seconds on the pilot's puzzles, the same
    puzzles' A and floor rows from the calibration runs, and the GPU-hours the arm would take on the reported suite if
    it spent there what it spent per puzzle here."""
    reported = len(json.loads(pathlib.Path("data/depth_suite_test.json").read_text())["puzzles"]) \
        if pathlib.Path("data/depth_suite_test.json").exists() else 720
    rows = {}
    for path in sorted((RUNS / "pilot").glob("*.jsonl")):
        rows[path.stem] = load_jsonl(path)
    if not rows:
        print("no pilot rows")
        return
    ids = {r["id"] for rs in rows.values() for r in rs}
    for arm in ("environment", "floor"):
        rows[arm] = [r for r in load_jsonl(RUNS / "val" / f"{arm}.*.jsonl") if r["id"] in ids]
    print(f"Pilot: {len(ids)} calibration puzzles; the reported suite has {reported}.\n")
    print("| arm | puzzles | solved | found | seconds per puzzle (to the solve or the cap) | nodes per second | "
          "network passes per node | GPU-hours on the reported suite at this rate |")
    print("|---|---|---|---|---|---|---|---|")
    for arm in ("environment", "floor", "gradient", "control", "scored"):
        rs = rows.get(arm)
        if not rs:
            continue
        ends = [r["at_found"] or r["final"] for r in rs]
        seconds = [e["seconds"] for e in ends]
        gpu = arm in ("gradient", "control", "scored")
        hours = f"{np.mean(seconds) * reported / 3600:.1f}" if gpu else "-"
        passes = med((e["network_passes"] / e["nodes_expanded"] for e in ends if e["nodes_expanded"]), 0) if gpu else "-"
        print(f"| {arm} | {len(rs)} | {sum(r['solved'] for r in rs)} | {sum(r['found'] for r in rs)} | "
              f"{np.mean(seconds):.1f} (median {np.median(seconds):.1f}) | "
              f"{med((e['nodes_expanded'] / e['seconds'] for e in ends if e['seconds'] > 0), 0)} | {passes} | {hours} |")
    hw = {arm: rs[0]["meta"]["hardware"] for arm, rs in rows.items() if rs}
    print("\nHardware: " + "; ".join(f"{arm} {h.get('gpu', '')} {h.get('cpu')} ({h.get('host')}, job {h.get('slurm_job')})"
                                     for arm, h in hw.items()))
    print("\nPer puzzle (solved: seconds to solve; '-': not solved by the cap):\n")
    arms = [a for a in ("environment", "floor", "gradient", "control", "scored") if rows.get(a)]
    print("| puzzle | " + " | ".join(arms) + " |")
    print("|---|" + "---|" * len(arms))
    by = {a: {r["id"]: r for r in rows[a]} for a in arms}
    for pid in sorted(ids, key=lambda i: (int(i.split("-d")[1].split("-")[0]), i)):
        cells = []
        for a in arms:
            r = by[a].get(pid)
            cells.append("?" if r is None else (f"{r['at_found']['seconds']:.2f}" if r["solved"] else "-"))
        print(f"| {pid} | " + " | ".join(cells) + " |")
    for arm in ("floor", "gradient", "control", "scored"):
        if arm not in by or "environment" not in by:
            continue
        both = [pid for pid in by[arm] if by[arm][pid]["solved"] and by["environment"].get(pid, {}).get("solved")]
        same = sum(by[arm][pid]["program"] == by["environment"][pid]["program"] for pid in both)
        print(f"\n{arm}: solved by both it and A {len(both)}; the same program as A's {same}")


def shortcut_report(args):
    """Hidden-program lengths after shortcuts (`scripts/puzzles/shortcut_lengths.py`), against the label and against
    each arm's success on the same puzzles."""
    path = RUNS / f"shortcut_lengths_{args.suite}.json"
    data = json.loads(path.read_text())
    rows = {r["id"]: r for r in data["rows"]}
    print(f"{len(rows)} puzzles of `{args.suite}`; every reduced program replays on the examples: "
          f"{all(r['replays'] for r in rows.values())}; {data['workers']} workers, {data['seconds'] / 60:.0f} min\n")
    lengths = sorted({r["reduced_length"] for r in rows.values()})
    bins = [(4, 4), (5, 5), (6, 6), (7, 8), (9, 16)]
    name = lambda b: str(b[0]) if b[0] == b[1] else f"{b[0]} to {b[1]}"
    print("Reduced length by label (puzzles):\n")
    print("| label | " + " | ".join(name(b) for b in bins) + " | median reduced |")
    print("|---|" + "---|" * (len(bins) + 1))
    for d in sorted({r["depth"] for r in rows.values()}):
        rs = [r["reduced_length"] for r in rows.values() if r["depth"] == d]
        print(f"| {d} | " + " | ".join(str(sum(b[0] <= x <= b[1] for x in rs)) for b in bins)
              + f" | {np.median(rs):.1f} |")
    print(f"\nReduced lengths present: {lengths}")
    arms = {}
    for arm in ("environment", "floor"):
        arms[arm] = {r["id"]: r for r in load_jsonl(RUNS / args.suite / f"{arm}.*.jsonl")}
    print("\nSolved by the cap (and found), by reduced length:\n")
    print("| reduced length | puzzles | " + " | ".join(f"{a} solved | {a} found" for a in arms) + " |")
    print("|---|---|" + "---|---|" * len(arms))
    for b in bins:
        ids = [i for i, r in rows.items() if b[0] <= r["reduced_length"] <= b[1]]
        cells = []
        for a, rs in arms.items():
            have = [rs[i] for i in ids if i in rs]
            cells += [f"{np.mean([r['solved'] for r in have]):.2f}" if have else "-",
                      f"{np.mean([r['found'] for r in have]):.2f}" if have else "-"]
        print(f"| {name(b)} | {len(ids)} | " + " | ".join(cells) + " |")
    print("\nBy source and reduced length (A solved / puzzles):\n")
    print("| source | " + " | ".join(name(b) for b in bins) + " |")
    print("|---|" + "---|" * len(bins))
    for s in SOURCES:
        ids_s = [i for i, r in rows.items() if r["source"] == s]
        if not ids_s:
            continue
        cells = []
        for b in bins:
            ids = [i for i in ids_s if b[0] <= rows[i]["reduced_length"] <= b[1]]
            cells.append(f"{sum(arms['environment'][i]['solved'] for i in ids if i in arms['environment'])} / {len(ids)}")
        print(f"| {s} | " + " | ".join(cells) + " |")
    env = arms["environment"]
    lab = np.array([rows[i]["depth"] for i in rows if i in env])
    red = np.array([rows[i]["reduced_length"] for i in rows if i in env])
    sol = np.array([env[i]["solved"] for i in rows if i in env], dtype=float)
    def rank(x):
        order = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
        for v in np.unique(x):
            order[x == v] = order[x == v].mean()
        return order
    rho = lambda x, y: float(np.corrcoef(rank(x), rank(y))[0, 1])
    print(f"\nSpearman correlation with A solved (270 puzzles): label {rho(lab, sol):+.2f}, reduced length {rho(red, sol):+.2f}")
    print(f"Reduced programs that also pass the test: {sum(r['test_passes'] for r in rows.values())} of {len(rows)}")
    found = [i for i in rows if i in env and env[i]["found"]]
    shorter = sum(len(env[i]["program"]) < rows[i]["reduced_length"] for i in found)
    equal = sum(len(env[i]["program"]) == rows[i]["reduced_length"] for i in found)
    print(f"A's found programs against the reduced length ({len(found)} found): shorter {shorter}, equal {equal}, "
          f"longer {len(found) - shorter - equal}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["suite", "calibration", "gate", "benchmark", "pilot", "shortcuts", "step9"])
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--suite", default="val")
    parser.add_argument("--arm", default="environment")
    args = parser.parse_args()
    {"suite": suite, "calibration": calibration, "gate": gate_report, "benchmark": benchmark, "pilot": pilot, "shortcuts": shortcut_report, "step9": step9}[args.what](args)


if __name__ == "__main__":
    main()
