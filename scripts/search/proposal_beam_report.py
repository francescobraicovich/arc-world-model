#!/usr/bin/env python3
"""Tables of the beam over gradient proposals next to the model-free controls, by hidden depth and by shortest found length.

    python scripts/search/proposal_beam_report.py runs/post2/chain_vae_seed0 --controls runs/post2/puzzle_suite

Reads <run_dir>/<method><suffix>.json for each of the suffixes (the parts of a split run, merged by depth) for the three methods of proposal_beam_search.py and
<controls>_{best,random_beam,exact_beam,bfs}.json (keys <name>_depth<d>, per puzzle in suite order).
Prints, per hidden depth: solved share, how many solutions had the hidden length and how many were
shorter, median interpreter runs, network passes and seconds; then solved share by the shortest
program length any method found for the puzzle; then, per depth group, the puzzles solved by only one
of two methods.
"""
import argparse
import json
import pathlib
import statistics

CONTROLS = ("best", "random_beam", "exact_beam", "bfs")
METHODS = ("proposal_beam", "proposal_beam_rescored", "network_ranked_beam")
PAIRS = (("proposal_beam", "random_beam"), ("proposal_beam", "network_ranked_beam"), ("proposal_beam", "best"),
         ("proposal_beam", "exact_beam"), ("proposal_beam_rescored", "random_beam"))
GROUPS = {"2": (2,), "3-4": (3, 4), "5-6": (5, 6)}


def load(args):
    """{method name: {depth: [per-puzzle record]}} from every file that exists."""
    found = {}
    for name in METHODS:
        for suffix in args.suffixes.split(","):
            path = pathlib.Path(args.run_dir) / f"{name}{suffix}.json"
            if path.exists():
                report = json.loads(path.read_text())
                found.setdefault(name, {}).update({int(k.rsplit("depth", 1)[1]): v["per_puzzle"] for k, v in report.items() if "_depth" in k})
    for name in CONTROLS:
        path = pathlib.Path(f"{args.controls}_{name}.json")
        if path.exists():
            report = json.loads(path.read_text())
            found[name] = {int(k.rsplit("depth", 1)[1]): v["per_puzzle"] for k, v in report.items() if k.startswith(name)}
    return found


def median(records, key):
    values = [r[key] for r in records if r.get(key) is not None]
    return f"{statistics.median(values):,.0f}" if values else "-"


def seconds(records):
    return f"{statistics.median(r['seconds'] for r in records):.1f}"


def shortest(found, depth, index):
    """The shortest program any method found for a puzzle."""
    lengths = [r[depth][index]["found_length"] for r in found.values()
               if depth in r and index < len(r[depth]) and r[depth][index]["found_length"] is not None]
    return min(lengths) if lengths else None


def by_hidden_depth(found, depths):
    print("\nBy hidden depth: solved / puzzles; solutions with the hidden length (= h) or shorter (< h); median runs, passes, seconds")
    print(f"{'method':24s}" + "".join(f"{'depth ' + str(d):>40s}" for d in depths))
    for name, per_depth in found.items():
        cells = []
        for depth in depths:
            records = per_depth.get(depth)
            if not records:
                cells.append(f"{'-':>40s}")
                continue
            solved = [r for r in records if r["solved"]]
            same = sum(r["found_length"] == depth for r in solved)
            cells.append(f"{len(solved):>3d}/{len(records):<3d} ={same:<3d}<{len(solved) - same:<3d} {median(records, 'runs'):>9s} "
                         f"{median(records, 'network_passes'):>9s} {seconds(records):>6s}")
        print(f"{name:24s}" + "".join(f"{c:>40s}" for c in cells))


def by_found_length(found, depths):
    print("\nBy shortest program found by any method (a puzzle solved by a 3-action program counts as depth 3): solved / puzzles")
    lengths = {}
    for depth in depths:
        for index in range(len(next(iter(found.values())).get(depth, []))):
            lengths.setdefault(shortest(found, depth, index), []).append((depth, index))
    keys = sorted(lengths, key=lambda k: (k is None, k))
    print(f"{'method':24s}" + "".join(f"{('none' if k is None else 'length ' + str(k)):>14s}" for k in keys))
    for name, per_depth in found.items():
        cells = []
        for key in keys:
            solved = sum(per_depth[d][i]["solved"] for d, i in lengths[key] if d in per_depth and i < len(per_depth[d]))
            total = sum(1 for d, i in lengths[key] if d in per_depth and i < len(per_depth[d]))
            cells.append(f"{solved}/{total}")
        print(f"{name:24s}" + "".join(f"{c:>14s}" for c in cells))


def paired(found, depths):
    print("\nPaired: puzzles solved by only the first method / only the second / both (of n)")
    for first, second in PAIRS:
        if first not in found or second not in found:
            continue
        cells = []
        for label, group in GROUPS.items():
            only_first = only_second = both = total = 0
            for depth in group:
                if depth in depths and depth in found[first] and depth in found[second]:
                    for a, b in zip(found[first][depth], found[second][depth]):
                        total += 1
                        only_first += a["solved"] and not b["solved"]
                        only_second += b["solved"] and not a["solved"]
                        both += a["solved"] and b["solved"]
            cells.append(f"depth {label}: {only_first}/{only_second}/{both} of {total}")
        print(f"{first} vs {second}: " + "; ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--controls", default="runs/post2/puzzle_suite")
    parser.add_argument("--suffixes", default="", help="comma-separated suffixes of the files to merge, one per job, e.g. _depth1,_depth2-4,_depth5-6")
    parser.add_argument("--depths", default="1,2,3,4,5,6")
    args = parser.parse_args()
    depths = [int(d) for d in args.depths.split(",")]
    found = load(args)
    print(f"{args.run_dir}  (controls: {args.controls})")
    by_hidden_depth(found, depths)
    by_found_length(found, depths)
    paired(found, depths)


if __name__ == "__main__":
    main()
