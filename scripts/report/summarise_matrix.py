#!/usr/bin/env python3
"""The cells of the 2 x 2 side by side, from their eval_v2.json files.

    python scripts/report/summarise_matrix.py runs/small/v2_*_compositional runs/small/v2_*_holistic
    python scripts/report/summarise_matrix.py runs/small/v2_* --file eval_rows50000.json

Prints, per set, the exact next grid on rows the action changes (the copy baseline scores 0 there), the changed-cell
accuracy, and the exact match of rollouts after 6 and 10 steps, all on seen triples; and the held-out triples for the
compositional cells. Intervals are 95% cluster bootstraps over groups.
"""
import argparse
import json
import pathlib


def fmt(value, low=None, high=None):
    if value is None:
        return "    -    "
    text = f"{value:.3f}"
    return text if low is None or high is None else f"{text} [{low:.2f},{high:.2f}]"


def label(run, report):
    return pathlib.Path(run).name.replace("v2_", "")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--file", default="eval_v2.json")
    parser.add_argument("--json", help="also write the table's numbers to this file")
    args = parser.parse_args()

    reports = {}
    for run in args.runs:
        path = pathlib.Path(run) / args.file
        if path.exists():
            reports[label(run, None)] = json.loads(path.read_text())
        else:
            print(f"(no {path})")
    if not reports:
        return
    sets = list(next(iter(reports.values()))["sets"])
    width = max(len(name) for name in reports) + 2

    def block(title, getter):
        print(f"\n{title}")
        print(f"{'set':<28s}" + "".join(f"{name:<{max(width, 20)}s}" for name in reports))
        for one in sets:
            print(f"{one:<28s}" + "".join(f"{getter(report, one):<{max(width, 20)}s}" for report in reports.values()))

    def row_value(rows, key="exact_match", triple="seen"):
        def get(report, one):
            summary = report["sets"][one]["model"].get(triple, {}).get(rows, {})
            if not summary.get("n"):
                return "    -    "
            suffix = {"exact_match": ("exact_low", "exact_high"), "changed_accuracy": ("changed_low", "changed_high")}[key]
            return fmt(summary[key], summary.get(suffix[0]), summary.get(suffix[1]))
        return get

    def copy_value(report, one):
        summary = report["sets"][one]["copy"]["seen"]["all"]
        return fmt(summary.get("exact_match")) if summary.get("n") else "    -    "

    def roll(h, which="seen"):
        def get(report, one):
            result = report["rollout"][one]["model"].get(which, {})
            curve = result.get("exact_by_horizon", [])
            if len(curve) < h or curve[h - 1] is None:
                return "    -    "
            return fmt(curve[h - 1], result["exact_low"][h - 1], result["exact_high"][h - 1]) + f" n={result['n_by_horizon'][h - 1]}"
        return get

    block("exact next grid, rows the action changes, seen triples", row_value("changing"))
    block("changed-cell accuracy, rows the action changes, seen triples", row_value("changing", "changed_accuracy"))
    block("exact next grid, all rows, seen triples (copy baseline in the next table)", row_value("all"))
    block("copy baseline, exact on all rows (the share of no-ops)", copy_value)
    block("exact next grid, rows the action changes, HELD-OUT triples (compositional cells only)",
          row_value("changing", triple="heldout"))
    block("rollout of 6 steps, exact, success programs on seen triples", roll(6))
    block("rollout of 10 steps, exact, success programs on seen triples", roll(10))
    block("rollout of 6 steps, exact, programs through any triple (compositional cells only)", roll(6, "any"))

    first = next(iter(reports.values()))
    if any("colour_accuracy" in first["sets"][one]["model"]["seen"]["all"] for one in sets):
        block("colour accuracy, all rows, seen triples",
              lambda report, one: fmt(report["sets"][one]["model"]["seen"]["all"].get("colour_accuracy")))

    if args.json:
        summary = {name: {"checkpoint": r["checkpoint"], "epoch": r["epoch"], "action_embedding": r["action_embedding"],
                          "loss_weights": r["loss_weights"],
                          "sets": {one: r["sets"][one]["model"] for one in sets},
                          "rollout": {one: r["rollout"][one]["model"] for one in sets}} for name, r in reports.items()}
        pathlib.Path(args.json).write_text(json.dumps(summary, indent=1))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
