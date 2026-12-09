#!/usr/bin/env python3
"""The low-data comparison of the 2 x 2's embedding column, with each cell's table learning rate chosen on validation.

    python scripts/report/select_table_rate.py runs/small/short

`runs/small/short/<cell>_n<rows>_x<multiplier>/eval.json` are the short runs of runs/small/run_short.sh: one run per
cell, number of training rows and multiplier of the action tables' learning rate, each with its own schedule. For every
(cell, rows) the multiplier is the one with the best mean exact next grid on changing rows (seen triples) over the
validation sets, ties to the smaller; the numbers reported are the test sets of that run. A multiplier at the top of
the grid is marked `edge`: the best rate may lie beyond it.
"""
import argparse
import json
import pathlib
import re
from collections import defaultdict

NAME = re.compile(r"(?P<cell>.+)_n(?P<rows>\d+)_x(?P<mult>[\d.]+)$")


def exact(report, name):
    one = report["sets"][name]["model"]["seen"]["changing"]
    return one["exact_match"], one["exact_low"], one["exact_high"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root")
    parser.add_argument("--json", help="also write the table's numbers to this file")
    args = parser.parse_args()

    runs = defaultdict(dict)                                    # (rows, cell) -> multiplier -> report
    for path in sorted(pathlib.Path(args.root).glob("*/eval.json")):
        found = NAME.match(path.parent.name)
        if found:
            runs[int(found["rows"]), found["cell"]][float(found["mult"])] = json.loads(path.read_text())
    chosen, table = {}, []
    for (rows, cell), by_mult in sorted(runs.items()):
        val = {m: sum(exact(r, n)[0] for n in r["sets"] if n.endswith("/val")) / sum(n.endswith("/val") for n in r["sets"])
               for m, r in by_mult.items()}
        best = min(val, key=lambda m: (-round(val[m], 6), m))
        chosen[rows, cell] = (best, val, by_mult[best])
    cells = sorted({cell for _, cell in chosen})
    for rows in sorted({rows for rows, _ in chosen}):
        print(f"\n{rows:,} training rows")
        for cell in cells:
            if (rows, cell) not in chosen:
                continue
            best, val, report = chosen[rows, cell]
            grid = "  ".join(f"x{m:g} {v:.3f}" for m, v in sorted(val.items()))
            edge = "  edge" if best == max(val) and len(val) > 1 else ""
            print(f"  {cell:<26s} chosen x{best:g}{edge}   mean val exact: {grid}")
            tests = {n: exact(report, n) for n in report["sets"] if n.endswith("/test")}
            table.append({"rows": rows, "cell": cell, "multiplier": best, "val": val, "test": tests})
            for name, (value, low, high) in tests.items():
                print(f"      {name:<28s} {value:.3f} [{low:.2f},{high:.2f}]")
        pair = [row for row in table if row["rows"] == rows]
        comp = next((r for r in pair if r["cell"].endswith("compositional")), None)
        hol = next((r for r in pair if r["cell"].endswith("holistic")), None)
        if comp and hol:
            diff = {n: 100 * (comp["test"][n][0] - hol["test"][n][0]) for n in comp["test"] if n in hol["test"]}
            print("  compositional minus holistic on test, points: "
                  + "  ".join(f"{n.split('/', 1)[1]} {d:+.1f}" for n, d in diff.items()))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
